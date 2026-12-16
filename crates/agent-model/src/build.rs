//! Turning a [`ModelContext`] into a [`ModelRequest`].
//!
//! # Roles chosen for non-conversation entries
//!
//! A model context contains more than user and assistant turns, and providers accept only a
//! narrow set of roles. Every non-conversation entry therefore becomes a **user** message with
//! a bracketed label, never a second system message: a system message may only lead a request
//! (the seam models it as [`ModelRequest::system`]), and mid-conversation system messages are
//! not portable across providers. A user message is accepted everywhere, keeps the
//! assistant/tool pairing intact, and still tells the model what it is reading.
//!
//! - **Checkpoint / Handoff**: a user message labelled as a summary of earlier work, placed
//!   first, with the Checkpoint's `turn_context` in a second labelled section when present.
//!   This is where the summarized history used to be, so the model reads it as the start of
//!   the conversation rather than as a new instruction.
//! - **SystemNote**: a user message prefixed with `[System note]`, kept at its place in the
//!   transcript so a configuration change reads in the order it happened.
//! - **Attention / Answer**: user messages that state the question and the human answer.
//!   Approved and rejected answers read differently.
//! - **ChildSpawned**: a short user message naming the Child and the request it was given, so
//!   a later report can be connected to what was asked.
//! - **ChildReported**: a user message labelled as a report from a Child.
//! - **Unknown**: skipped, because this version has no text to show for it.
//!
//! # Tool-result images
//!
//! A tool result may carry [`agent_core::ImageRef`] values next to its text. The transcript
//! holds only references; [`build_request_with_images`] asks the caller's
//! [`ImageResolver`] for the bytes. An image the resolver supplies becomes [`ImageContent`] on
//! the tool message, in order, with the text unchanged. An image the resolver reports missing
//! (or any image when [`Limits::send_images`] is `false`) is never dropped silently: the tool
//! message text gains a bracketed line naming its MIME type and size so the model knows it
//! exists but is not shown.

use std::collections::HashMap;

use agent_core::{AnswerValue, AttentionKind, ContextEntry, EntryKind, ModelContext, ToolCallId};

use crate::error::ModelError;
use crate::image::{ImageResolver, NoImages};
use crate::request::{
    ImageContent, Limits, Message, ModelRequest, ToolDefinition, ToolResultMessage,
};

/// Builds the provider-neutral request for one Step.
///
/// The context's Checkpoint or Handoff summary leads the conversation; the rest of the entries
/// follow in context order. Every assistant tool call is immediately followed by its tool
/// result: an assistant call without a result is [`ModelError::DanglingToolCall`], and a result
/// without a call is [`ModelError::OrphanToolResult`].
///
/// Tool arguments and tool-result text are copied verbatim: arguments keep the exact string the
/// model produced, and result text is `ToolOutput::visible_text` (preview plus reference for
/// externally stored output).
///
/// This signature takes no resolver and behaves as if there are no images to resolve: a tool
/// result that lists images still produces a valid request, and each image is described in the
/// tool message text as unavailable. Call [`build_request_with_images`] to resolve image bytes
/// from an archive.
pub fn build_request(
    context: &ModelContext,
    system: &str,
    tools: &[ToolDefinition],
    limits: Limits,
) -> Result<ModelRequest, ModelError> {
    build_request_with_images(context, system, tools, limits, &NoImages)
}

/// Builds the provider-neutral request for one Step, resolving tool-result images through
/// `resolver`.
///
/// This is [`build_request`] with an [`ImageResolver`]: for each tool result that carries
/// [`agent_core::ImageRef`] values, the resolver's bytes become [`ImageContent`] on the tool
/// message, in the order the tool produced them, and the message text is unchanged. An image
/// the resolver returns `None` for is described in the tool message text as
/// `[image <mime> (<bytes> bytes) is not available]`, and no [`ImageContent`] is added.
///
/// When [`Limits::send_images`] is `false`, the resolver is not consulted at all: every image
/// is described as `[image <mime> (<bytes> bytes) not shown]` and none is attached.
pub fn build_request_with_images(
    context: &ModelContext,
    system: &str,
    tools: &[ToolDefinition],
    limits: Limits,
    resolver: &dyn ImageResolver,
) -> Result<ModelRequest, ModelError> {
    let entries = context.entries();
    let mut result_positions: HashMap<&ToolCallId, Vec<usize>> = HashMap::new();
    let mut tool_messages: Vec<Option<Message>> = Vec::with_capacity(entries.len());
    for (index, entry) in entries.iter().enumerate() {
        match entry.kind() {
            EntryKind::ToolResult {
                call_id,
                tool_name,
                output,
                failed,
            } => {
                result_positions.entry(call_id).or_default().push(index);
                let result = tool_result_message(
                    entry,
                    call_id,
                    tool_name,
                    output.visible_text(),
                    *failed,
                    resolver,
                    limits.send_images(),
                );
                tool_messages.push(Some(Message::Tool(result)));
            }
            _ => tool_messages.push(None),
        }
    }

    let mut consumed = vec![false; entries.len()];
    let mut messages = Vec::with_capacity(entries.len());

    // The summary always leads the conversation, even if a caller handed in a context whose
    // entries are ordered differently.
    let checkpoint_index = entries.iter().position(|entry| {
        matches!(
            entry.kind(),
            EntryKind::Checkpoint { .. } | EntryKind::Handoff { .. }
        )
    });
    if let Some(index) = checkpoint_index {
        consumed[index] = true;
        messages.push(summary_message(&entries[index], context.turn_context()));
    }

    for (index, entry) in entries.iter().enumerate() {
        if consumed[index] {
            continue;
        }
        match entry.kind() {
            EntryKind::UserMessage { text } => messages.push(Message::user(text.clone())),
            EntryKind::AssistantMessage {
                text,
                reasoning,
                tool_calls,
            } => {
                if text.is_empty() && reasoning.is_none() && tool_calls.is_empty() {
                    // An empty assistant turn says nothing and some providers reject it.
                    continue;
                }
                messages.push(Message::Assistant {
                    text: text.clone(),
                    reasoning: reasoning.clone(),
                    tool_calls: tool_calls.clone(),
                });
                for call in tool_calls {
                    let position = result_positions
                        .get(call.call_id())
                        .into_iter()
                        .flatten()
                        .copied()
                        .find(|position| *position > index && !consumed[*position]);
                    let Some(position) = position else {
                        return Err(ModelError::DanglingToolCall {
                            call_id: call.call_id().clone(),
                        });
                    };
                    consumed[position] = true;
                    if let Some(message) = tool_messages[position].take() {
                        messages.push(message);
                    }
                }
            }
            EntryKind::ToolResult { call_id, .. } => {
                // Reaching an unconsumed result means no assistant turn declared its call
                // before it, or the same call was answered twice.
                return Err(ModelError::OrphanToolResult {
                    call_id: call_id.clone(),
                });
            }
            EntryKind::Checkpoint { .. } | EntryKind::Handoff { .. } => {
                // A second summary stays at its place in the conversation.
                messages.push(summary_message(entry, None));
            }
            EntryKind::Attention { prompt, kind, .. } => messages.push(Message::user(match kind {
                AttentionKind::Approval => format!("[Approval requested from the user]\n{prompt}"),
                AttentionKind::Question => format!("[Question to the user]\n{prompt}"),
            })),
            EntryKind::Answer { answer, .. } => messages.push(Message::user(match answer {
                AnswerValue::Approved => "[Answer from the user] approved".to_owned(),
                AnswerValue::Rejected => "[Answer from the user] rejected".to_owned(),
                AnswerValue::Text(text) => format!("[Answer from the user]\n{text}"),
            })),
            EntryKind::ChildSpawned { child_id, request } => messages.push(Message::user(format!(
                "[Child {child_id} started with this request]\n{request}"
            ))),
            EntryKind::ChildReported { child_id, report } => messages.push(Message::user(format!(
                "[Report from child {child_id}]\n{report}"
            ))),
            EntryKind::SystemNote { text } => {
                messages.push(Message::user(format!("[System note] {text}")));
            }
            EntryKind::Unknown => {}
        }
    }

    Ok(ModelRequest::new(system, messages, tools.to_vec(), limits))
}

/// Builds the tool message for one tool result, resolving or describing its images.
///
/// The text is `visible_text` untouched unless an image cannot be sent: each missing or hidden
/// image appends one bracketed line naming its MIME type and size. Resolved images are attached
/// in tool order and never add text.
fn tool_result_message(
    entry: &ContextEntry,
    call_id: &ToolCallId,
    tool_name: &str,
    text: &str,
    failed: bool,
    resolver: &dyn ImageResolver,
    send_images: bool,
) -> ToolResultMessage {
    let images = entry.tool_images();
    if images.is_empty() {
        return ToolResultMessage::new(call_id.clone(), tool_name.to_owned(), text, failed);
    }
    let mut described_text = text.to_owned();
    let mut content = Vec::with_capacity(images.len());
    for image in images {
        if !send_images {
            push_image_line(
                &mut described_text,
                &format!(
                    "[image {} ({} bytes) not shown]",
                    image.mime_type(),
                    image.original_bytes()
                ),
            );
            continue;
        }
        match resolver.resolve(image.reference()) {
            Some(data) => content.push(ImageContent::new(image.mime_type(), data)),
            None => push_image_line(
                &mut described_text,
                &format!(
                    "[image {} ({} bytes) is not available]",
                    image.mime_type(),
                    image.original_bytes()
                ),
            ),
        }
    }
    let message = ToolResultMessage::new(
        call_id.clone(),
        tool_name.to_owned(),
        described_text,
        failed,
    );
    if content.is_empty() {
        message
    } else {
        message.with_images(content)
    }
}

/// Appends one bracketed image description to a tool result's text on its own line.
fn push_image_line(text: &mut String, line: &str) {
    if !text.is_empty() {
        text.push('\n');
    }
    text.push_str(line);
}

/// Renders a Checkpoint or Handoff entry, plus optional current-turn context, as one message.
fn summary_message(entry: &ContextEntry, turn_context: Option<&str>) -> Message {
    let (label, summary): (&str, &str) = match entry.kind() {
        EntryKind::Checkpoint { summary, .. } => ("[Summary of earlier work]", summary.as_str()),
        EntryKind::Handoff { summary, .. } => {
            ("[Summary of earlier work (handoff)]", summary.as_str())
        }
        _ => ("[Summary of earlier work]", ""),
    };
    let mut text = format!("{label}\n{summary}");
    if let Some(turn_context) = turn_context {
        text.push_str("\n\n[Current turn context]\n");
        text.push_str(turn_context);
    }
    Message::user(text)
}
