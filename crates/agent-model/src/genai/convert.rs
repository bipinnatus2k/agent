//! Pure conversions between the model seam and `genai` chat types.
//!
//! Nothing here performs I/O, so every mapping is unit-tested without a network.
//! `genai` types appear only in this module and in [`crate::genai`]; the [`crate::Model`]
//! interface never mentions them.

use agent_core::{ToolCall, ToolCallId};
use genai::chat::{
    Binary, ChatMessage, ChatOptions, ChatRequest, ChatResponse, ContentPart, MessageContent, Tool,
    ToolCall as GenaiToolCall, ToolResponse,
};
use serde_json::Value;

use crate::reply::{ModelReply, StopReason, Usage};
use crate::request::{
    ImageContent, Limits, Message, ModelRequest, ToolDefinition, ToolResultMessage,
};

/// Builds a `genai` chat request from a [`ModelRequest`].
///
/// The system prompt becomes `ChatRequest::system`; messages keep their order, and an assistant
/// turn carries its tool calls as content parts after its text.
pub fn to_genai_request(request: &ModelRequest) -> ChatRequest {
    let mut chat_request = ChatRequest::default();
    if !request.system().is_empty() {
        chat_request.system = Some(request.system().to_owned());
    }
    let mut messages = Vec::with_capacity(request.messages().len());
    for message in request.messages() {
        messages.extend(convert_message(message));
    }
    chat_request.messages = messages;
    if !request.tools().is_empty() {
        chat_request.tools = Some(to_genai_tools(request.tools()));
    }
    chat_request
}

/// Builds the `genai` tool list from seam tool definitions.
pub fn to_genai_tools(tools: &[ToolDefinition]) -> Vec<Tool> {
    tools
        .iter()
        .map(|tool| {
            Tool::new(tool.name())
                .with_description(tool.description())
                .with_schema(tool.parameters().clone())
        })
        .collect()
}

/// Builds `genai` chat options from seam limits (temperature and output-token cap only).
pub fn to_genai_options(limits: Limits) -> ChatOptions {
    ChatOptions {
        max_tokens: limits.max_output_tokens(),
        temperature: limits.temperature().map(f64::from),
        ..ChatOptions::default()
    }
}

/// Converts a complete `genai` response into a [`ModelReply`].
///
/// The stop reason is [`StopReason::ToolUse`] whenever the reply carries tool calls,
/// [`StopReason::MaxTokens`] for a length stop, [`StopReason::Other`] for provider reasons the
/// seam does not model (for example a content filter), and [`StopReason::EndTurn`] otherwise.
/// Tool-call argument strings are preserved exactly when the provider left them as a string;
/// arguments that arrived parsed are re-serialized compactly.
pub fn from_genai_response(response: ChatResponse) -> ModelReply {
    let text = response.content.joined_texts().unwrap_or_default();
    let reasoning = response
        .reasoning_content
        .as_deref()
        .filter(|reasoning| !reasoning.is_empty())
        .map(str::to_owned)
        .or_else(|| response.content.joined_reasoning_content());
    let tool_calls = response
        .content
        .tool_calls()
        .into_iter()
        .enumerate()
        .filter_map(|(index, call)| core_tool_call(call, index))
        .collect::<Vec<_>>();
    let usage = usage_from_genai(&response.usage);
    let stop = stop_reason(response.stop_reason.as_ref(), !tool_calls.is_empty());
    ModelReply::new(text, reasoning, tool_calls, usage, stop)
}

/// Converts one request message into one or more `genai` messages.
///
/// A tool message that carries images becomes the tool response followed by a user message with
/// the images, because providers reject binary parts in a tool-role message.
fn convert_message(message: &Message) -> Vec<ChatMessage> {
    match message {
        Message::User { text, images } => vec![user_message(text, images)],
        Message::Assistant {
            text,
            reasoning,
            tool_calls,
        } => {
            let mut content = MessageContent::default();
            if !text.is_empty() {
                content.push(ContentPart::Text(text.clone()));
            }
            for call in tool_calls {
                content.push(ContentPart::ToolCall(genai_tool_call(call)));
            }
            let mut message = ChatMessage::assistant(content);
            if let Some(reasoning) = reasoning.as_deref().filter(|value| !value.is_empty()) {
                message = message.with_reasoning_content(Some(reasoning.to_owned()));
            }
            vec![message]
        }
        Message::Tool(result) => tool_messages(result),
    }
}

/// Builds a user message, appending any images as binary content parts.
fn user_message(text: &str, images: &[ImageContent]) -> ChatMessage {
    if images.is_empty() {
        return ChatMessage::user(text);
    }
    let mut content = MessageContent::default();
    if !text.is_empty() {
        content.push(ContentPart::Text(text.to_owned()));
    }
    content.extend(images.iter().map(binary_part));
    ChatMessage::user(content)
}

/// Builds the tool response for a tool result, followed by a user message for its images.
fn tool_messages(result: &ToolResultMessage) -> Vec<ChatMessage> {
    let response = ToolResponse {
        call_id: result.call_id().as_str().to_owned(),
        fn_name: Some(result.tool_name().to_owned()),
        content: result.text().to_owned(),
    };
    let mut messages = vec![ChatMessage::tool(MessageContent::from_tool_responses(
        vec![response],
    ))];
    if !result.images().is_empty() {
        let text = format!(
            "[Images returned by tool `{}` for call `{}`]",
            result.tool_name(),
            result.call_id()
        );
        messages.push(user_message(&text, result.images()));
    }
    messages
}

/// Converts a seam tool call into a `genai` tool call.
///
/// The seam keeps the argument string exactly as the model produced it; `genai` stores arguments
/// as JSON, so a valid JSON string is parsed and anything else is kept as a string. An empty
/// argument string becomes an empty object, which is what a no-argument call means.
fn genai_tool_call(call: &ToolCall) -> GenaiToolCall {
    GenaiToolCall {
        call_id: call.call_id().as_str().to_owned(),
        fn_name: call.name().to_owned(),
        fn_arguments: parse_arguments(call.arguments()),
        thought_signatures: None,
    }
}

/// Parses a model-produced argument string for `genai`, keeping it verbatim when not JSON.
fn parse_arguments(arguments: &str) -> Value {
    if arguments.trim().is_empty() {
        return Value::Object(serde_json::Map::new());
    }
    serde_json::from_str(arguments).unwrap_or_else(|_| Value::String(arguments.to_owned()))
}

/// Converts one provider tool call into an `agent-core` tool call.
///
/// A provider that omits the call id gets a synthesized `call-<n>` so the runtime can still
/// correlate the result it sends back.
pub(crate) fn core_tool_call(call: &GenaiToolCall, index: usize) -> Option<ToolCall> {
    let raw_id = if call.call_id.is_empty() {
        format!("call-{index}")
    } else {
        call.call_id.clone()
    };
    let call_id = ToolCallId::new(raw_id).ok()?;
    Some(ToolCall::new(
        call_id,
        call.fn_name.clone(),
        arguments_string(&call.fn_arguments),
    ))
}

/// Renders a `genai` argument value as the string the runtime stores.
pub(crate) fn arguments_string(arguments: &Value) -> String {
    match arguments {
        Value::String(arguments) => arguments.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

/// Maps a `genai` usage report onto seam usage, treating missing or negative counts as zero.
pub(crate) fn usage_from_genai(usage: &genai::chat::Usage) -> Usage {
    let input_tokens = usage
        .prompt_tokens
        .and_then(|tokens| u32::try_from(tokens).ok())
        .unwrap_or_default();
    let output_tokens = usage
        .completion_tokens
        .and_then(|tokens| u32::try_from(tokens).ok())
        .unwrap_or_default();
    let cached_input_tokens = usage
        .prompt_tokens_details
        .as_ref()
        .and_then(|details| details.cached_tokens)
        .and_then(|tokens| u32::try_from(tokens).ok());
    Usage::new(input_tokens, output_tokens, cached_input_tokens)
}

/// Maps a `genai` stop reason onto the seam's stop reason.
pub(crate) fn stop_reason(
    reason: Option<&genai::chat::StopReason>,
    has_tool_calls: bool,
) -> StopReason {
    if has_tool_calls {
        return StopReason::ToolUse;
    }
    match reason {
        None => StopReason::EndTurn,
        Some(genai::chat::StopReason::Completed(_))
        | Some(genai::chat::StopReason::StopSequence(_))
        | Some(genai::chat::StopReason::ToolCall(_)) => StopReason::EndTurn,
        Some(genai::chat::StopReason::MaxTokens(_)) => StopReason::MaxTokens,
        Some(genai::chat::StopReason::ContentFilter(raw) | genai::chat::StopReason::Other(raw)) => {
            StopReason::Other(raw.clone())
        }
    }
}

/// Encodes bytes as standard base64 with padding, for providers that take inline images.
fn base64_encode(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut encoded = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let first = u32::from(chunk[0]);
        let second = chunk.get(1).copied().map_or(0, u32::from);
        let third = chunk.get(2).copied().map_or(0, u32::from);
        let triple = (first << 16) | (second << 8) | third;
        encoded.push(char::from(ALPHABET[((triple >> 18) & 0x3f) as usize]));
        encoded.push(char::from(ALPHABET[((triple >> 12) & 0x3f) as usize]));
        if chunk.len() > 1 {
            encoded.push(char::from(ALPHABET[((triple >> 6) & 0x3f) as usize]));
        } else {
            encoded.push('=');
        }
        if chunk.len() > 2 {
            encoded.push(char::from(ALPHABET[(triple & 0x3f) as usize]));
        } else {
            encoded.push('=');
        }
    }
    encoded
}

/// Builds a binary content part from raw image bytes.
fn binary_part(image: &ImageContent) -> ContentPart {
    ContentPart::Binary(Binary::from_base64(
        image.mime_type(),
        base64_encode(image.data()),
        None,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_matches_known_vectors() {
        let vectors = [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ];
        for (input, expected) in vectors {
            assert_eq!(base64_encode(input.as_bytes()), expected, "input {input:?}");
        }
    }
}
