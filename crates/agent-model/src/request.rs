//! Provider-neutral model request types.
//!
//! These types are the request half of the model seam: `agent-core` Transcript entries are
//! translated into them by [`crate::build_request`], and adapters translate them into a
//! provider's wire format. No provider type appears here.

use agent_core::{ToolCall, ToolCallId};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The role of a conversation message in a [`ModelRequest`].
///
/// The system prompt is not a message; it is [`ModelRequest::system`], which every adapter
/// places before the conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MessageRole {
    /// A user, a human answer, a Child report, or runtime context shown to the model.
    User,
    /// A model turn, optionally carrying tool calls.
    Assistant,
    /// The result of one tool call.
    Tool,
}

/// Binary content attached to a user or tool message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageContent {
    mime_type: String,
    data: Vec<u8>,
}

impl ImageContent {
    /// Creates image content from a MIME type such as `image/png` and the raw bytes.
    pub fn new(mime_type: impl Into<String>, data: impl Into<Vec<u8>>) -> Self {
        Self {
            mime_type: mime_type.into(),
            data: data.into(),
        }
    }

    /// Returns the MIME type of the payload.
    pub fn mime_type(&self) -> &str {
        &self.mime_type
    }

    /// Returns the raw (not encoded) image bytes.
    pub fn data(&self) -> &[u8] {
        &self.data
    }
}

/// A tool result turn addressed to one assistant tool call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolResultMessage {
    call_id: ToolCallId,
    tool_name: String,
    text: String,
    failed: bool,
    images: Vec<ImageContent>,
}

impl ToolResultMessage {
    /// Creates a tool result message from the call it answers and the text the model may see.
    pub fn new(
        call_id: ToolCallId,
        tool_name: impl Into<String>,
        text: impl Into<String>,
        failed: bool,
    ) -> Self {
        Self {
            call_id,
            tool_name: tool_name.into(),
            text: text.into(),
            failed,
            images: Vec::new(),
        }
    }

    /// Attaches image content returned by the tool.
    pub fn with_images(mut self, images: Vec<ImageContent>) -> Self {
        self.images = images;
        self
    }

    /// Returns the assistant tool call this message answers.
    pub fn call_id(&self) -> &ToolCallId {
        &self.call_id
    }

    /// Returns the name of the tool that produced the result.
    pub fn tool_name(&self) -> &str {
        &self.tool_name
    }

    /// Returns the text the model reads, exactly as `agent_core::ToolOutput::visible_text`.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Returns whether the tool reported a failure.
    ///
    /// Failure is metadata for the runtime and adapters; it does not decorate [`Self::text`]
    /// because a Hand tool's own error text is what the model reads.
    pub fn failed(&self) -> bool {
        self.failed
    }

    /// Returns images returned by the tool.
    pub fn images(&self) -> &[ImageContent] {
        &self.images
    }
}

/// One conversation message in a [`ModelRequest`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Message {
    /// A user turn: text and optional images.
    User {
        /// Text shown to the model.
        text: String,
        /// Images shown with the text.
        images: Vec<ImageContent>,
    },
    /// An assistant turn: visible text, optional reasoning, and any tool calls it requested.
    Assistant {
        /// Text the model produced.
        text: String,
        /// Reasoning the model produced, when the provider exposes it.
        reasoning: Option<String>,
        /// Tool calls requested by this turn, in model order.
        tool_calls: Vec<ToolCall>,
    },
    /// A tool result turn.
    Tool(ToolResultMessage),
}

impl Message {
    /// Creates a text-only user message.
    pub fn user(text: impl Into<String>) -> Self {
        Self::User {
            text: text.into(),
            images: Vec::new(),
        }
    }

    /// Creates a user message carrying text and images.
    pub fn user_with_images(text: impl Into<String>, images: Vec<ImageContent>) -> Self {
        Self::User {
            text: text.into(),
            images,
        }
    }

    /// Creates an assistant message without tool calls.
    pub fn assistant(text: impl Into<String>) -> Self {
        Self::Assistant {
            text: text.into(),
            reasoning: None,
            tool_calls: Vec::new(),
        }
    }

    /// Creates an assistant message that requested `tool_calls`.
    pub fn assistant_with_tool_calls(text: impl Into<String>, tool_calls: Vec<ToolCall>) -> Self {
        Self::Assistant {
            text: text.into(),
            reasoning: None,
            tool_calls,
        }
    }

    /// Attaches reasoning to an assistant message; ignored for other roles.
    pub fn with_reasoning(mut self, reasoning: impl Into<String>) -> Self {
        if let Self::Assistant {
            reasoning: slot, ..
        } = &mut self
        {
            *slot = Some(reasoning.into());
        }
        self
    }

    /// Creates a tool result message.
    pub fn tool_result(result: ToolResultMessage) -> Self {
        Self::Tool(result)
    }

    /// Attaches images to a user or tool message; ignored for assistant messages.
    pub fn with_images(mut self, images: Vec<ImageContent>) -> Self {
        match &mut self {
            Self::User { images: slot, .. } => *slot = images,
            Self::Tool(result) => result.images = images,
            Self::Assistant { .. } => {}
        }
        self
    }

    /// Returns this message's role.
    pub fn role(&self) -> MessageRole {
        match self {
            Self::User { .. } => MessageRole::User,
            Self::Assistant { .. } => MessageRole::Assistant,
            Self::Tool(_) => MessageRole::Tool,
        }
    }

    /// Returns the text of a user or assistant message.
    ///
    /// For a tool message the text lives on [`ToolResultMessage::text`] instead.
    pub fn text(&self) -> Option<&str> {
        match self {
            Self::User { text, .. } | Self::Assistant { text, .. } => Some(text),
            Self::Tool(_) => None,
        }
    }

    /// Returns the reasoning of an assistant message.
    pub fn reasoning(&self) -> Option<&str> {
        match self {
            Self::Assistant { reasoning, .. } => reasoning.as_deref(),
            _ => None,
        }
    }

    /// Returns the tool calls of an assistant message.
    pub fn tool_calls(&self) -> &[ToolCall] {
        match self {
            Self::Assistant { tool_calls, .. } => tool_calls,
            _ => &[],
        }
    }

    /// Returns the images of a user or tool message.
    pub fn images(&self) -> &[ImageContent] {
        match self {
            Self::User { images, .. } => images,
            Self::Tool(result) => &result.images,
            Self::Assistant { .. } => &[],
        }
    }

    /// Returns the tool result if this is a tool message.
    pub fn as_tool_result(&self) -> Option<&ToolResultMessage> {
        match self {
            Self::Tool(result) => Some(result),
            _ => None,
        }
    }
}

/// A tool the model may call, described by JSON Schema.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    name: String,
    description: String,
    parameters: Value,
}

impl ToolDefinition {
    /// Creates a tool definition from a name, a description, and a JSON Schema.
    pub fn new(name: impl Into<String>, description: impl Into<String>, parameters: Value) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
        }
    }

    /// Returns the tool name the model must use in a tool call.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the description shown to the model.
    pub fn description(&self) -> &str {
        &self.description
    }

    /// Returns the JSON Schema of the tool arguments.
    pub fn parameters(&self) -> &Value {
        &self.parameters
    }
}

/// Optional sampling limits for one model call.
///
/// There is deliberately no reasoning-effort setting: the runtime does not tune provider
/// reasoning knobs.
///
/// `send_images` is the one non-sampling knob here: the runtime maps the configuration's
/// `Vision` setting (`auto | always | never`) onto it, and `build_request` consults it when it
/// decides whether a tool result's images are attached or described in text instead. It lives on
/// `Limits` rather than in a new field on [`ModelRequest`] so existing callers that build a
/// request from four arguments keep their exact signature. It defaults to `true`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Limits {
    max_output_tokens: Option<u32>,
    temperature: Option<f32>,
    #[serde(default = "default_send_images")]
    send_images: bool,
}

/// The default for [`Limits::send_images`]: images are sent when a resolver supplies them.
fn default_send_images() -> bool {
    true
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_output_tokens: None,
            temperature: None,
            send_images: true,
        }
    }
}

impl Limits {
    /// Creates limits from an optional output-token cap and an optional temperature.
    ///
    /// Images are sent by default; use [`Self::with_send_images`] to turn them off.
    pub fn new(max_output_tokens: Option<u32>, temperature: Option<f32>) -> Self {
        Self {
            max_output_tokens,
            temperature,
            send_images: true,
        }
    }

    /// Sets the maximum number of output tokens.
    pub fn with_max_output_tokens(mut self, max_output_tokens: u32) -> Self {
        self.max_output_tokens = Some(max_output_tokens);
        self
    }

    /// Sets the sampling temperature.
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Sets whether images referenced by tool results are sent to the model.
    ///
    /// When `false`, `build_request` does not resolve images at all: each is described in the
    /// tool message text as not shown, and no image content is attached to the request.
    pub fn with_send_images(mut self, send_images: bool) -> Self {
        self.send_images = send_images;
        self
    }

    /// Returns the maximum number of output tokens, if capped.
    pub fn max_output_tokens(&self) -> Option<u32> {
        self.max_output_tokens
    }

    /// Returns the sampling temperature, if set.
    pub fn temperature(&self) -> Option<f32> {
        self.temperature
    }

    /// Returns whether images referenced by tool results should be sent to the model.
    ///
    /// Defaults to `true`.
    pub fn send_images(&self) -> bool {
        self.send_images
    }
}

/// What a Step asks the model: a system prompt, the conversation, tools, and limits.
///
/// Built by the runtime through [`crate::build_request_with_images`], which resolves image
/// references, or through [`crate::build_request`], which describes images as unavailable
/// instead of resolving them. Callers with content the Transcript cannot express may also build
/// one directly.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelRequest {
    system: String,
    messages: Vec<Message>,
    tools: Vec<ToolDefinition>,
    limits: Limits,
}

impl ModelRequest {
    /// Creates a request from its parts.
    pub fn new(
        system: impl Into<String>,
        messages: Vec<Message>,
        tools: Vec<ToolDefinition>,
        limits: Limits,
    ) -> Self {
        Self {
            system: system.into(),
            messages,
            tools,
            limits,
        }
    }

    /// Replaces the system prompt.
    pub fn with_system(mut self, system: impl Into<String>) -> Self {
        self.system = system.into();
        self
    }

    /// Replaces the conversation messages.
    pub fn with_messages(mut self, messages: Vec<Message>) -> Self {
        self.messages = messages;
        self
    }

    /// Replaces the tool definitions.
    pub fn with_tools(mut self, tools: Vec<ToolDefinition>) -> Self {
        self.tools = tools;
        self
    }

    /// Replaces the sampling limits.
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    /// Returns the system message placed before the conversation.
    pub fn system(&self) -> &str {
        &self.system
    }

    /// Returns the conversation messages in model order.
    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    /// Returns the tools offered to the model.
    pub fn tools(&self) -> &[ToolDefinition] {
        &self.tools
    }

    /// Returns the sampling limits.
    pub fn limits(&self) -> Limits {
        self.limits
    }
}
