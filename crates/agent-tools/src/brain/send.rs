//! The `send` tool.

use agent_plugin::{Tool, ToolCallRequest, ToolCallResponse, ToolContext, ToolError, ToolKind};
use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;

use super::{BrainEffect, BrainReply, BrainTool};
use crate::schema::parameters_schema;

/// The `send` tool: sends a message to another Conversation.
#[derive(Debug, Clone, Copy, Default)]
pub struct SendTool;

/// The arguments `send` accepts.
#[derive(Debug, Deserialize, JsonSchema)]
struct SendArguments {
    /// The name of the target Conversation.
    to: String,
    /// The message to deliver.
    message: String,
    /// Whether to deliver while the target is still working.
    ///
    /// `true` takes effect after the target's current batch of tool calls; `false` queues the
    /// message for after the target's current Run.
    steer: bool,
}

impl SendTool {
    /// Builds the reply for validated arguments.
    fn reply(&self, call: ToolCallRequest) -> Result<BrainReply, ToolError> {
        let arguments: SendArguments = call.parse_arguments()?;
        let response = if arguments.steer {
            ToolCallResponse::success(format!(
                "Message delivered to `{}`; it takes effect after the current batch of tool calls.",
                arguments.to
            ))
        } else {
            ToolCallResponse::success(format!(
                "Message queued for `{}`; it is read after the current Run ends.",
                arguments.to
            ))
        };
        Ok(BrainReply::new(
            response,
            BrainEffect::Send {
                to: arguments.to,
                message: arguments.message,
                steer: arguments.steer,
            },
        ))
    }
}

#[async_trait]
impl Tool for SendTool {
    fn name(&self) -> &str {
        "send"
    }

    fn description(&self) -> &str {
        "Sends a message to another Conversation by name. With `steer` it applies after that \
         Conversation's current tool calls; without it, after its current Run ends."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        parameters_schema::<SendArguments>()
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
impl BrainTool for SendTool {
    fn tool(&self) -> &dyn Tool {
        self
    }

    async fn execute_brain(&self, call: ToolCallRequest) -> Result<BrainReply, ToolError> {
        self.reply(call)
    }
}
