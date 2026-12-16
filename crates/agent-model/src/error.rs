//! The error type returned by the model seam.

use agent_core::ToolCallId;
use thiserror::Error;

/// Everything that can go wrong while turning a Transcript into a request, calling a
/// provider, or turning a provider answer back into [`agent_core`] types.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ModelError {
    /// An assistant turn requested a tool call that has no result in the model context.
    ///
    /// This is a runtime bug, not something to send to a provider: a request whose
    /// assistant turn promises a tool call without its result is invalid for every adapter.
    #[error("assistant tool call `{call_id}` has no tool result in the model context")]
    DanglingToolCall {
        /// The call that is missing its result.
        call_id: ToolCallId,
    },

    /// A tool result in the model context has no matching assistant tool call.
    ///
    /// Usually the assistant turn was summarized or removed while its result stayed
    /// visible; a provider would reject the request.
    #[error("tool result for call `{call_id}` has no matching assistant tool call")]
    OrphanToolResult {
        /// The result that cannot be attached to a call.
        call_id: ToolCallId,
    },

    /// The environment variable holding the API key is not set.
    #[error("model API key environment variable `{name}` is not set")]
    MissingApiKey {
        /// Name of the environment variable that was consulted, never its value.
        name: String,
    },

    /// The environment variable holding the API key is set but empty.
    #[error("model API key environment variable `{name}` is set but empty")]
    EmptyApiKey {
        /// Name of the environment variable that was consulted, never its value.
        name: String,
    },

    /// The environment variable holding the API key cannot be read as text.
    #[error("model API key environment variable `{name}` cannot be read as text: {reason}")]
    InvalidApiKey {
        /// Name of the environment variable that was consulted, never its value.
        name: String,
        /// Why the value could not be used.
        reason: String,
    },

    /// The adapter configuration is unusable.
    #[error("invalid model configuration: {message}")]
    InvalidConfig {
        /// What is wrong with the configuration.
        message: String,
    },

    /// The provider call failed.
    #[error("model provider call failed: {message}")]
    Provider {
        /// A provider-supplied or transport-supplied description.
        message: String,
    },

    /// A [`crate::ScriptedModel`] was asked for more replies than it was given.
    #[error("scripted model has no reply left in its queue")]
    ScriptedModelExhausted,
}
