//! The `write` tool.

use agent_plugin::{
    HandWork, Tool, ToolCallRequest, ToolCallResponse, ToolContext, ToolError, ToolKind,
};
use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;

use crate::schema::parameters_schema;

/// The `write` tool: writes a whole text file in the Conversation's Hand.
#[derive(Debug, Clone, Copy, Default)]
pub struct WriteTool;

/// The arguments `write` accepts.
#[derive(Debug, Deserialize, JsonSchema)]
struct WriteArguments {
    /// Path to write, interpreted by the Hand.
    path: String,
    /// The complete new contents of the file.
    content: String,
}

#[async_trait]
impl Tool for WriteTool {
    fn name(&self) -> &str {
        "write"
    }

    fn description(&self) -> &str {
        "Writes a whole text file in the Hand, replacing anything already at the path, and returns \
         what the Hand did."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        parameters_schema::<WriteArguments>()
    }

    fn kind(&self) -> ToolKind {
        ToolKind::Hand
    }

    async fn execute(
        &self,
        call: ToolCallRequest,
        ctx: &dyn ToolContext,
    ) -> Result<ToolCallResponse, ToolError> {
        let arguments: WriteArguments = call.parse_arguments()?;
        ctx.run_in_hand_with_images(HandWork::WriteFile {
            path: arguments.path,
            content: arguments.content,
        })
        .await
    }
}
