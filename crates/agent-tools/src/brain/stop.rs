//! The `stop` tool.

use agent_plugin::{Tool, ToolCallRequest, ToolCallResponse, ToolContext, ToolError, ToolKind};
use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;

use super::{BrainEffect, BrainReply, BrainTool};
use crate::schema::parameters_schema;

/// The `stop` tool: stops a Run.
///
/// With a target it stops that Conversation's current Run; without one it stops the current
/// Conversation's Run.
#[derive(Debug, Clone, Copy, Default)]
pub struct StopTool;

/// The arguments `stop` accepts.
#[derive(Debug, Deserialize, JsonSchema)]
struct StopArguments {
    /// The Conversation to stop, or `None` for this Conversation's current Run.
    target: Option<String>,
}

impl StopTool {
    /// Builds the reply for validated arguments.
    fn reply(&self, call: ToolCallRequest) -> Result<BrainReply, ToolError> {
        let arguments: StopArguments = call.parse_arguments()?;
        let response = match &arguments.target {
            Some(target) => ToolCallResponse::success(format!("Stop requested for `{target}`.")),
            None => {
                ToolCallResponse::success("Stop requested for this Conversation's current Run.")
            }
        };
        Ok(BrainReply::new(
            response,
            BrainEffect::Stop {
                target: arguments.target,
            },
        ))
    }
}

#[async_trait]
impl Tool for StopTool {
    fn name(&self) -> &str {
        "stop"
    }

    fn description(&self) -> &str {
        "Stops a Run: give a Conversation's name to stop its current Run, or omit the target to \
         stop this Run."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        parameters_schema::<StopArguments>()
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
impl BrainTool for StopTool {
    fn tool(&self) -> &dyn Tool {
        self
    }

    async fn execute_brain(&self, call: ToolCallRequest) -> Result<BrainReply, ToolError> {
        self.reply(call)
    }
}
