//! The `wait` tool.

use agent_plugin::{Tool, ToolCallRequest, ToolCallResponse, ToolContext, ToolError, ToolKind};
use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;

use super::{BrainEffect, BrainReply, BrainTool};
use crate::arguments::{ArgumentError, require_at_least};
use crate::schema::parameters_schema;

/// The `wait` tool: waits for other Conversations to finish their current Runs.
#[derive(Debug, Clone, Copy, Default)]
pub struct WaitTool;

/// The arguments `wait` accepts.
#[derive(Debug, Deserialize, JsonSchema)]
struct WaitArguments {
    /// The names of the Conversations to wait for; at least one.
    targets: Vec<String>,
    /// Give up waiting after this many seconds, or `None` to wait without a limit.
    timeout_seconds: Option<u64>,
}

impl WaitTool {
    /// Validates the arguments and builds the reply.
    fn reply(&self, call: ToolCallRequest) -> Result<BrainReply, ToolError> {
        let arguments: WaitArguments = call.parse_arguments()?;
        if arguments.targets.is_empty() {
            return Err(ArgumentError::invalid(
                "`targets` must name at least one Conversation to wait for",
            )
            .for_tool(self.name()));
        }
        if let Some(timeout_seconds) = arguments.timeout_seconds {
            require_at_least("timeout_seconds", timeout_seconds, 1)
                .map_err(|error| error.for_tool(self.name()))?;
        }
        let targets = arguments.targets.join("`, `");
        let response = match arguments.timeout_seconds {
            Some(timeout_seconds) => ToolCallResponse::success(format!(
                "Waiting for `{targets}` (up to {timeout_seconds} seconds)."
            )),
            None => ToolCallResponse::success(format!("Waiting for `{targets}`.")),
        };
        Ok(BrainReply::new(
            response,
            BrainEffect::Wait {
                targets: arguments.targets,
                timeout_seconds: arguments.timeout_seconds,
            },
        ))
    }
}

#[async_trait]
impl Tool for WaitTool {
    fn name(&self) -> &str {
        "wait"
    }

    fn description(&self) -> &str {
        "Waits for the named Conversations to finish their current Runs, or until the timeout \
         passes."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        parameters_schema::<WaitArguments>()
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
impl BrainTool for WaitTool {
    fn tool(&self) -> &dyn Tool {
        self
    }

    async fn execute_brain(&self, call: ToolCallRequest) -> Result<BrainReply, ToolError> {
        self.reply(call)
    }
}
