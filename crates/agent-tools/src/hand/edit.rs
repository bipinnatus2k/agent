//! The `edit` tool.

use agent_plugin::{
    HandWork, Tool, ToolCallRequest, ToolCallResponse, ToolContext, ToolError, ToolKind,
};
use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;

use crate::arguments::{ArgumentError, require_non_empty};
use crate::schema::parameters_schema;

/// The `edit` tool: replaces an exact piece of text in a file in the Conversation's Hand.
///
/// The Hand decides how an exact-string replacement is performed, including what happens when the
/// text occurs more than once; this tool only validates the arguments and sends the work.
#[derive(Debug, Clone, Copy, Default)]
pub struct EditTool;

/// The arguments `edit` accepts.
#[derive(Debug, Deserialize, JsonSchema)]
struct EditArguments {
    /// Path to edit, interpreted by the Hand.
    path: String,
    /// The exact text to find; it must not be empty.
    old: String,
    /// The text to put in its place; it must differ from `old`.
    new: String,
}

impl EditTool {
    /// Validates the arguments and turns them into the work the Hand runs.
    fn work(&self, arguments: EditArguments) -> Result<HandWork, ToolError> {
        require_non_empty("old", &arguments.old).map_err(|error| error.for_tool(self.name()))?;
        if arguments.old == arguments.new {
            return Err(ArgumentError::invalid(
                "`old` and `new` are identical, so the edit would not change the file",
            )
            .for_tool(self.name()));
        }
        Ok(HandWork::EditFile {
            path: arguments.path,
            old: arguments.old,
            new: arguments.new,
        })
    }
}

#[async_trait]
impl Tool for EditTool {
    fn name(&self) -> &str {
        "edit"
    }

    fn description(&self) -> &str {
        "Replaces an exact piece of text in a file in the Hand; `old` must be non-empty and differ \
         from `new`. Returns what the Hand did."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        parameters_schema::<EditArguments>()
    }

    fn kind(&self) -> ToolKind {
        ToolKind::Hand
    }

    async fn execute(
        &self,
        call: ToolCallRequest,
        ctx: &dyn ToolContext,
    ) -> Result<ToolCallResponse, ToolError> {
        let arguments: EditArguments = call.parse_arguments()?;
        let work = self.work(arguments)?;
        ctx.run_in_hand_with_images(work).await
    }
}
