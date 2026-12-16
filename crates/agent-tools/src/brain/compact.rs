//! The `compact` tool.

use agent_plugin::{Tool, ToolCallRequest, ToolCallResponse, ToolContext, ToolError, ToolKind};
use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;

use super::{BrainEffect, BrainReply, BrainTool};
use crate::schema::parameters_schema;

/// The `compact` tool: asks for a Compaction of the Conversation's context.
///
/// `keep` carries the agent's own instructions for what must be preserved. With `handoff`, the
/// Compaction also writes a Handoff: a Checkpoint that marks the current work as finished for now.
#[derive(Debug, Clone, Copy, Default)]
pub struct CompactTool;

/// The arguments `compact` accepts.
#[derive(Debug, Deserialize, JsonSchema)]
struct CompactArguments {
    /// The agent's instructions for what must be preserved; free text, possibly empty.
    keep: String,
    /// Whether to also write a Handoff that marks the current work as finished for now.
    handoff: bool,
}

impl CompactTool {
    /// Builds the reply for validated arguments.
    fn reply(&self, call: ToolCallRequest) -> Result<BrainReply, ToolError> {
        let arguments: CompactArguments = call.parse_arguments()?;
        let response = if arguments.handoff {
            ToolCallResponse::success(
                "Compaction requested, with a Handoff that marks this work as finished for now.",
            )
        } else {
            ToolCallResponse::success("Compaction requested.")
        };
        Ok(BrainReply::new(
            response,
            BrainEffect::Compact {
                keep: arguments.keep,
                handoff: arguments.handoff,
            },
        ))
    }
}

#[async_trait]
impl Tool for CompactTool {
    fn name(&self) -> &str {
        "compact"
    }

    fn description(&self) -> &str {
        "Compacts this Conversation's context into a Checkpoint, keeping what `keep` says matters. \
         With `handoff`, also writes a Handoff that marks this work as finished for now."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        parameters_schema::<CompactArguments>()
    }

    fn kind(&self) -> ToolKind {
        ToolKind::Brain
    }

    async fn execute(
        &self,
        call: ToolCallRequest,
        _ctx: &dyn ToolContext,
    ) -> Result<ToolCallResponse, ToolError> {
        Ok(self.reply(call)?.response)
    }
}

#[async_trait]
impl BrainTool for CompactTool {
    fn tool(&self) -> &dyn Tool {
        self
    }

    async fn execute_brain(&self, call: ToolCallRequest) -> Result<BrainReply, ToolError> {
        self.reply(call)
    }
}
