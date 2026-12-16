//! The `status` tool.

use agent_plugin::{Tool, ToolCallRequest, ToolCallResponse, ToolContext, ToolError, ToolKind};
use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;

use super::{BrainEffect, BrainReply, BrainTool};
use crate::schema::parameters_schema;

/// The `status` tool: reports what a Conversation is doing.
///
/// The runtime answers this tool itself, because only the runtime knows the current state. The
/// [`ToolCallResponse`] this tool returns therefore carries a placeholder text that the runtime
/// replaces with the real status before the model sees the result; the tool's own output is never
/// the answer. The [`BrainEffect::Status`] value is what tells the runtime which Conversation to
/// describe.
#[derive(Debug, Clone, Copy, Default)]
pub struct StatusTool;

/// The arguments `status` accepts.
#[derive(Debug, Deserialize, JsonSchema)]
struct StatusArguments {
    /// The Conversation to describe, or `None` for this Conversation.
    target: Option<String>,
}

impl StatusTool {
    /// Builds the reply, including the placeholder text the runtime replaces.
    fn reply(&self, call: ToolCallRequest) -> Result<BrainReply, ToolError> {
        let arguments: StatusArguments = call.parse_arguments()?;
        let response = match &arguments.target {
            Some(target) => ToolCallResponse::success(format!(
                "The runtime replaces this text with the status of `{target}`."
            )),
            None => ToolCallResponse::success(
                "The runtime replaces this text with the status of this Conversation.",
            ),
        };
        Ok(BrainReply::new(
            response,
            BrainEffect::Status {
                target: arguments.target,
            },
        ))
    }
}

#[async_trait]
impl Tool for StatusTool {
    fn name(&self) -> &str {
        "status"
    }

    fn description(&self) -> &str {
        "Reports what a Conversation is doing: its current Run, the Step it is in and anything it \
         waits for. Omit the target to describe this Conversation."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        parameters_schema::<StatusArguments>()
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
impl BrainTool for StatusTool {
    fn tool(&self) -> &dyn Tool {
        self
    }

    async fn execute_brain(&self, call: ToolCallRequest) -> Result<BrainReply, ToolError> {
        self.reply(call)
    }
}
