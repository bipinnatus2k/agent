//! The built-in tool surface of the runtime.
//!
//! # The fixed surface
//!
//! Four **Hand tools** act on the outside world through the Conversation's Hand: `shell`, `read`,
//! `write` and `edit`. Seven **Brain tools** touch only the Conversation's own state: `spawn`,
//! `send`, `stop`, `status`, `wait`, `ask` and `compact`.
//!
//! There is deliberately no `list`, `search`, `glob` or `grep` tool. The Hand has a shell, and a
//! shell with `rg`, `ls`, `git ls-files` and `find` is a better file browser than four narrow
//! tools: one command can combine searching, filtering and listing, and the model already knows
//! how to use it. Narrow tools would spend model attention without adding reach.
//!
//! # Two kinds of tool
//!
//! A Hand tool describes its work as [`agent_plugin::HandWork`] and asks the
//! [`agent_plugin::ToolContext`] to run it; it never performs the work in the Brain's process. A
//! failed Hand outcome comes back as a failed [`agent_plugin::ToolCallResponse`], which is a
//! result for the model and does not end the Run.
//!
//! A Brain tool cannot change the Conversation itself, because the runtime owns that state. It
//! validates its arguments and returns a [`BrainEffect`] beside the text for the model; the
//! runtime performs the effect. The text and the effect travel beside each other on purpose: the
//! text is written for the model, the effect is machine data for the runtime, and neither is
//! parsed out of the other. The effect of a Brain tool becomes an [`agent_core::Input`] or a change
//! to the Conversation that the runtime applies.
//!
//! # `read` and images
//!
//! [`ReadTool`] treats a path whose extension is `png`, `jpg`, `jpeg`, `gif`, `webp` or `bmp`
//! (case-insensitive) as an image: it uses [`agent_plugin::HandWork::ReadImage`], stores the bytes
//! through the context and returns an image reference, so a vision-capable model can see the
//! image. Any other path is read as text. A line range on an image is an invalid call.
//!
//! # The plugin
//!
//! [`BuiltinPlugin`] bundles the whole surface under the plugin name `builtin`.
//! [`builtin_tools`] returns every tool in its model-facing [`agent_plugin::Tool`] view and
//! [`builtin_brain_tools`] returns the Brain tools as [`BrainTool`]s, which is how the runtime
//! reaches each [`BrainEffect`].

#![warn(missing_docs)]

mod arguments;
mod brain;
mod builtin;
mod hand;
mod image;
mod schema;

pub use brain::{
    AskKind, AskTool, BrainEffect, BrainReply, BrainTool, CompactTool, SendTool, SpawnTool,
    StatusTool, StopTool, WaitTool,
};
pub use builtin::{BuiltinPlugin, builtin_brain_tools, builtin_tools};
pub use hand::{EditTool, ReadTool, ShellTool, WriteTool};
