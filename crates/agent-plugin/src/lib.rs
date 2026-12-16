//! The plugin seam: the traits a Plugin implements and the Registry that holds installed
//! Plugins.
//!
//! A **Plugin** is an installable bundle of Tools, prompt sections and Hooks that a Conversation
//! references by name. This crate is only the seam: it knows nothing about how a Tool is
//! executed, which model a Conversation uses, or how a Hand is implemented. Those belong to the
//! runtime and to the crates behind it.
//!
//! A tool result carries its images by reference (an [`agent_core::ImageRef`]), never inline
//! bytes: the archive holds the payload and the Transcript stays small.
//!
//! # Plugins only tighten
//!
//! The most important invariant in this crate is that a Plugin may only make an action
//! **stricter**, never looser. The order of strictness is `Auto < Ask < Deny`, and
//! [`combine_verdicts`] always returns the stricter of the Verdict the configuration rules give
//! and the Verdict a plugin gives. A plugin can therefore add a necessary approval or refusal,
//! but it can never turn a `Deny` from the configuration into an `Auto` action.
//!
//! # Hot reload
//!
//! [`Registry::resolve`] returns owned [`std::sync::Arc`]s and never borrows from the registry's
//! lock. Code that already resolved its plugins keeps the plugin objects it got, even if a plugin
//! with the same name is installed later; new work resolves again and sees the new installation.
//! This is the decided semantics: a plugin replacement never changes a Run that is already in
//! flight, and it takes effect for the next work that resolves plugins.
//!
//! # What this crate does not do
//!
//! It does not execute Tools, run Hand work, talk to a model, assemble prompt text or evaluate
//! permission rules. It only defines the types those steps share.

#![warn(missing_docs)]

mod error;
mod hook;
mod plugin;
mod prompt;
mod registry;
mod tool;
mod verdict;

pub use error::ToolError;
pub use hook::{
    AfterToolHandler, BeforeRequestHandler, BeforeToolHandler, Hook, HookKind, HookVerdict, RunEnd,
    RunEndHandler, ToolResultView,
};
pub use plugin::Plugin;
pub use prompt::{PromptSection, PromptSlot};
pub use registry::{Registry, ResolvedPlugins};
pub use tool::{
    HandOutput, HandWork, ImageBytes, ImageBytesError, Tool, ToolCallRequest, ToolCallResponse,
    ToolContext, ToolKind,
};
pub use verdict::{combine_verdicts, hook_verdict_to_verdict};
