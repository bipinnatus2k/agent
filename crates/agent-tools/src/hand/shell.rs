//! The `shell` tool.

use agent_plugin::{
    HandWork, Tool, ToolCallRequest, ToolCallResponse, ToolContext, ToolError, ToolKind,
};
use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;

use crate::arguments::{require_at_least, require_non_empty};
use crate::schema::parameters_schema;

/// The `shell` tool: runs one command in the Conversation's Hand.
#[derive(Debug, Clone, Copy, Default)]
pub struct ShellTool;

/// The arguments `shell` accepts.
#[derive(Debug, Deserialize, JsonSchema)]
struct ShellArguments {
    /// The command line to run.
    command: String,
    /// The working directory, or `None` for the Hand's root.
    cwd: Option<String>,
    /// Give up and kill the process after this many seconds.
    timeout_seconds: Option<u64>,
}

impl ShellTool {
    /// Validates the arguments and turns them into the work the Hand runs.
    fn work(&self, arguments: ShellArguments) -> Result<HandWork, ToolError> {
        require_non_empty("command", &arguments.command)
            .map_err(|error| error.for_tool(self.name()))?;
        if let Some(timeout_seconds) = arguments.timeout_seconds {
            require_at_least("timeout_seconds", timeout_seconds, 1)
                .map_err(|error| error.for_tool(self.name()))?;
        }
        Ok(HandWork::Exec {
            command: arguments.command,
            cwd: arguments.cwd,
            timeout_seconds: arguments.timeout_seconds,
        })
    }
}

#[async_trait]
impl Tool for ShellTool {
    fn name(&self) -> &str {
        "shell"
    }

    fn description(&self) -> &str {
        "Runs a command in the Hand and returns its combined output and whether it failed. The \
         Hand has a shell with the usual tools, such as `rg`, `ls`, `git`, `find` and `sed`."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        parameters_schema::<ShellArguments>()
    }

    fn kind(&self) -> ToolKind {
        ToolKind::Hand
    }

    async fn execute(
        &self,
        call: ToolCallRequest,
        ctx: &dyn ToolContext,
    ) -> Result<ToolCallResponse, ToolError> {
        let arguments: ShellArguments = call.parse_arguments()?;
        let work = self.work(arguments)?;
        ctx.run_in_hand_with_images(work).await
    }
}
