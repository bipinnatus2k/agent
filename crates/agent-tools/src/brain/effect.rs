//! The effect a Brain tool declares and the reply that carries it.

use agent_plugin::{Tool, ToolCallRequest, ToolCallResponse, ToolError};
use async_trait::async_trait;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// What the runtime must do after a Brain tool ran.
///
/// A Brain tool does not change the Conversation itself: it validates the call and returns this
/// plain value, and the runtime performs the corresponding change. The value is serializable with
/// a `kind` tag and a `content` payload, so an effect can be recorded and replayed as data.
///
/// Most effects become an [`Input`](agent_core::Input) or a state change the runtime owns:
/// [`BrainEffect::SpawnChild`] and [`BrainEffect::Send`] lead to work by another Conversation,
/// [`BrainEffect::Ask`] raises an Attention, and [`BrainEffect::Compact`] changes what this
/// Conversation keeps in context. [`BrainEffect::Status`] is answered by the runtime itself,
/// because only the runtime knows the state being asked about.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "content", rename_all = "snake_case")]
pub enum BrainEffect {
    /// Start a Child Conversation. The Child runs in the background; the Parent is not blocked.
    SpawnChild {
        /// The name the Parent uses to refer to the Child.
        name: String,
        /// The Child's opening message: the work it is being asked to do.
        message: String,
        /// The Child's working root, or `None` for the default.
        root: Option<String>,
    },
    /// Send a message to another Conversation.
    Send {
        /// The name of the target Conversation.
        to: String,
        /// The message to deliver.
        message: String,
        /// Whether to deliver while the target is still working.
        ///
        /// `true` makes the message a Steer: it takes effect after the target's current batch of
        /// tool calls. `false` queues it as a Follow-up after the target's current Run.
        steer: bool,
    },
    /// Stop a Run.
    Stop {
        /// The Conversation whose current Run to stop, or `None` for the current Run.
        target: Option<String>,
    },
    /// Report what a Conversation is doing.
    ///
    /// The runtime knows the current state, so it answers this effect itself. The response text
    /// the tool returned is only a placeholder that the runtime replaces before the model sees
    /// the result.
    Status {
        /// The Conversation to describe, or `None` for this Conversation.
        target: Option<String>,
    },
    /// Wait for other Conversations to finish their current Runs.
    Wait {
        /// The Conversations to wait for; at least one.
        targets: Vec<String>,
        /// Give up waiting after this many seconds, or `None` to wait without a limit.
        timeout_seconds: Option<u64>,
    },
    /// Ask a human, raising an Attention. The Run pauses until the human answers.
    Ask {
        /// The question or the action to approve.
        question: String,
        /// Whether a text answer or an approval is wanted.
        kind: AskKind,
    },
    /// Compact the Conversation's context into a Checkpoint.
    Compact {
        /// The agent's own instructions for what must be preserved. Free text, possibly empty.
        keep: String,
        /// Whether to also write a Handoff marking the current work as finished for now.
        handoff: bool,
    },
}

/// What an `ask` wants from a human.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AskKind {
    /// A free-text answer.
    Question,
    /// A yes or no approval.
    Approval,
}

/// A Brain tool's reply: the text for the model plus the effect for the runtime.
///
/// The two payloads travel beside each other on purpose. [`BrainReply::response`] is written for
/// the model and may be reworded at any time; [`BrainReply::effect`] is machine data the runtime
/// acts on. Neither is parsed out of the other, so a sentence written for the model can never
/// change what the runtime does, and a runtime change never leaks into the model's view.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrainReply {
    /// The tool result the model sees.
    pub response: ToolCallResponse,
    /// The effect the runtime performs.
    pub effect: BrainEffect,
}

impl BrainReply {
    /// Creates a reply from its model-facing response and its runtime-facing effect.
    pub fn new(response: ToolCallResponse, effect: BrainEffect) -> Self {
        Self { response, effect }
    }
}

/// A Brain tool: a [`Tool`] that also reports the effect its call asks the runtime to perform.
///
/// There are two views on purpose. The model calls the tool through [`Tool`], which exposes only
/// the name, description, schema, kind and the model-facing [`ToolCallResponse`]. The runtime
/// calls [`BrainTool::execute_brain`], which returns the same response together with the
/// [`BrainEffect`] it must perform. A Brain tool's [`Tool::execute`] validates the call, builds
/// the same [`BrainReply`] and returns only its response, so nothing about the effect is stuffed
/// into the text the model reads.
#[async_trait]
pub trait BrainTool: Send + Sync {
    /// Returns this tool as the model-facing [`Tool`] view.
    fn tool(&self) -> &dyn Tool;

    /// Executes one call and returns the response plus the effect for the runtime.
    ///
    /// # Errors
    ///
    /// Returns [`ToolError::InvalidArguments`] when the arguments do not parse or violate the
    /// tool's rules; the error names the tool.
    async fn execute_brain(&self, call: ToolCallRequest) -> Result<BrainReply, ToolError>;
}
