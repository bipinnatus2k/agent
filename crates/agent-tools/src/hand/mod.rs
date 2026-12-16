//! Hand tools: they describe work for the Conversation's Hand.
//!
//! Every tool here builds a [`HandWork`](agent_plugin::HandWork) value and runs it through
//! [`ToolContext::run_in_hand_with_images`](agent_plugin::ToolContext::run_in_hand_with_images),
//! never through the Brain's own file system or shell. A Hand outcome with
//! [`HandOutput::failed`](agent_plugin::HandOutput::failed) set becomes a failed
//! [`ToolCallResponse`](agent_plugin::ToolCallResponse) with the Hand's text: that is a result for
//! the model, not an error that ends the Run.

mod edit;
mod read;
mod shell;
mod write;

pub use edit::EditTool;
pub use read::ReadTool;
pub use shell::ShellTool;
pub use write::WriteTool;
