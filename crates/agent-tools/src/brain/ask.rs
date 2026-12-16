//! The `ask` tool.

use agent_plugin::{Tool, ToolCallRequest, ToolCallResponse, ToolContext, ToolError, ToolKind};
use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;

use super::{AskKind, BrainEffect, BrainReply, BrainTool};
use crate::arguments::require_non_empty;
use crate::schema::parameters_schema;

/// The `ask` tool: asks a human a question or for an approval.
///
/// This raises an Attention. The Run pauses until the human answers, and the Answer reaches the
/// Conversation as an [`Input::Answer`](agent_core::Input::Answer).
#[derive(Debug, Clone, Copy, Default)]
pub struct AskTool;

/// The arguments `ask` accepts.
#[derive(Debug, Deserialize, JsonSchema)]
struct AskArguments {
    /// The question to ask, or the action to approve.
    question: String,
    /// Whether a text answer or a yes or no approval is wanted.
    kind: AskKind,
}

impl AskTool {
    /// Validates the arguments and builds the reply.
    fn reply(&self, call: ToolCallRequest) -> Result<BrainReply, ToolError> {
        let arguments: AskArguments = call.parse_arguments()?;
        require_non_empty("question", &arguments.question)
            .map_err(|error| error.for_tool(self.name()))?;
        let response = match arguments.kind {
            AskKind::Question => {
                ToolCallResponse::success(format!("Asked the human: {}", arguments.question))
            }
            AskKind::Approval => ToolCallResponse::success(format!(
                "Asked the human to approve: {}",
                arguments.question
            )),
        };
        Ok(BrainReply::new(
            response,
            BrainEffect::Ask {
                question: arguments.question,
                kind: arguments.kind,
            },
        ))
    }
}

#[async_trait]
impl Tool for AskTool {
    fn name(&self) -> &str {
        "ask"
    }

    fn description(&self) -> &str {
        "Asks a human a question or a yes or no approval, raising an Attention. The Run pauses \
         until the Answer arrives."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        parameters_schema::<AskArguments>()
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
impl BrainTool for AskTool {
    fn tool(&self) -> &dyn Tool {
        self
    }

    async fn execute_brain(&self, call: ToolCallRequest) -> Result<BrainReply, ToolError> {
        self.reply(call)
    }
}
