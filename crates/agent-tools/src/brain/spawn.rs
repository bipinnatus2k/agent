//! The `spawn` tool.

use agent_plugin::{Tool, ToolCallRequest, ToolCallResponse, ToolContext, ToolError, ToolKind};
use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;

use super::{BrainEffect, BrainReply, BrainTool};
use crate::arguments::{ArgumentError, require_non_empty};
use crate::schema::parameters_schema;

/// The `spawn` tool: starts a Child Conversation that runs in the background.
///
/// The tool returns at once. The Child reports back when it finishes, and that report reaches the
/// Parent as a new message.
#[derive(Debug, Clone, Copy, Default)]
pub struct SpawnTool;

/// The arguments `spawn` accepts.
#[derive(Debug, Deserialize, JsonSchema)]
struct SpawnArguments {
    /// The name the Parent uses to refer to the Child; it becomes part of an identifier, so it
    /// must not contain `/` or whitespace.
    name: String,
    /// The Child's opening message: the work it is being asked to do.
    message: String,
    /// The Child's working root, or `None` for the default.
    root: Option<String>,
}

impl SpawnTool {
    /// Validates the arguments and builds the reply.
    fn reply(&self, call: ToolCallRequest) -> Result<BrainReply, ToolError> {
        let arguments: SpawnArguments = call.parse_arguments()?;
        require_non_empty("name", &arguments.name).map_err(|error| error.for_tool(self.name()))?;
        if arguments
            .name
            .chars()
            .any(|value| value == '/' || value.is_whitespace())
        {
            return Err(
                ArgumentError::forbidden("name", "`/` or whitespace", &arguments.name)
                    .for_tool(self.name()),
            );
        }
        let response = ToolCallResponse::success(format!(
            "Child `{}` started in the background; it reports back when it finishes.",
            arguments.name
        ));
        Ok(BrainReply::new(
            response,
            BrainEffect::SpawnChild {
                name: arguments.name,
                message: arguments.message,
                root: arguments.root,
            },
        ))
    }
}

#[async_trait]
impl Tool for SpawnTool {
    fn name(&self) -> &str {
        "spawn"
    }

    fn description(&self) -> &str {
        "Starts a Child Conversation with a name and an opening message and returns at once. The \
         Child works in the background and reports back when it finishes."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        parameters_schema::<SpawnArguments>()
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
impl BrainTool for SpawnTool {
    fn tool(&self) -> &dyn Tool {
        self
    }

    async fn execute_brain(&self, call: ToolCallRequest) -> Result<BrainReply, ToolError> {
        self.reply(call)
    }
}
