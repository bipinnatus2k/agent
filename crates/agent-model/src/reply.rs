//! Provider-neutral model reply types.
//!
//! The reply half of the seam: one complete answer for a Step. Tool calls reuse
//! [`agent_core::ToolCall`] so the runtime can append them to the Transcript unchanged.

use agent_core::ToolCall;
use serde::{Deserialize, Serialize};

/// Token usage reported by a provider.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    input_tokens: u32,
    output_tokens: u32,
    cached_input_tokens: Option<u32>,
}

impl Usage {
    /// Creates usage from input, output, and optional cached input token counts.
    pub fn new(input_tokens: u32, output_tokens: u32, cached_input_tokens: Option<u32>) -> Self {
        Self {
            input_tokens,
            output_tokens,
            cached_input_tokens,
        }
    }

    /// Returns zero usage, for providers or test doubles that report nothing.
    pub fn zero() -> Self {
        Self::default()
    }

    /// Sets the cached input token count.
    pub fn with_cached_input_tokens(mut self, cached_input_tokens: u32) -> Self {
        self.cached_input_tokens = Some(cached_input_tokens);
        self
    }

    /// Returns the input (prompt) token count.
    pub fn input_tokens(&self) -> u32 {
        self.input_tokens
    }

    /// Returns the output (completion) token count.
    pub fn output_tokens(&self) -> u32 {
        self.output_tokens
    }

    /// Returns the input tokens served from a provider prompt cache, if reported.
    pub fn cached_input_tokens(&self) -> Option<u32> {
        self.cached_input_tokens
    }
}

/// Why the model stopped producing this reply.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum StopReason {
    /// The model finished its turn naturally.
    EndTurn,
    /// The model wants one or more tools executed before it continues.
    ToolUse,
    /// The output was truncated by the output-token limit.
    MaxTokens,
    /// A provider reason the seam does not model, preserved verbatim.
    Other(String),
}

/// One complete model reply for a Step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelReply {
    text: String,
    reasoning: Option<String>,
    tool_calls: Vec<ToolCall>,
    usage: Usage,
    stop: StopReason,
}

impl ModelReply {
    /// Creates a reply from its parts.
    pub fn new(
        text: impl Into<String>,
        reasoning: Option<String>,
        tool_calls: Vec<ToolCall>,
        usage: Usage,
        stop: StopReason,
    ) -> Self {
        Self {
            text: text.into(),
            reasoning,
            tool_calls,
            usage,
            stop,
        }
    }

    /// Creates a text-only reply that ends the turn.
    pub fn text(text: impl Into<String>) -> Self {
        Self::new(text, None, Vec::new(), Usage::zero(), StopReason::EndTurn)
    }

    /// Creates a reply that asks for tools to be executed.
    pub fn tool_calls(tool_calls: Vec<ToolCall>) -> Self {
        Self::new("", None, tool_calls, Usage::zero(), StopReason::ToolUse)
    }

    /// Replaces the reported usage.
    pub fn with_usage(mut self, usage: Usage) -> Self {
        self.usage = usage;
        self
    }

    /// Attaches reasoning produced by the model.
    pub fn with_reasoning(mut self, reasoning: impl Into<String>) -> Self {
        self.reasoning = Some(reasoning.into());
        self
    }

    /// Replaces the stop reason.
    pub fn with_stop(mut self, stop: StopReason) -> Self {
        self.stop = stop;
        self
    }

    /// Replaces the visible text.
    pub fn with_text(mut self, text: impl Into<String>) -> Self {
        self.text = text.into();
        self
    }

    /// Returns the visible assistant text.
    pub fn text_content(&self) -> &str {
        &self.text
    }

    /// Returns the model reasoning, when the provider exposes it.
    pub fn reasoning(&self) -> Option<&str> {
        self.reasoning.as_deref()
    }

    /// Returns the tool calls the model requested, with their argument strings untouched.
    pub fn requested_tool_calls(&self) -> &[ToolCall] {
        &self.tool_calls
    }

    /// Returns the reported usage.
    pub fn usage(&self) -> Usage {
        self.usage
    }

    /// Returns why the model stopped.
    pub fn stop(&self) -> &StopReason {
        &self.stop
    }
}
