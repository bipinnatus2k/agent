//! Brain tools: they declare an effect the runtime performs.
//!
//! A Brain tool touches only the Conversation's own state: spawning, messaging, stopping,
//! waiting, asking a human or compacting. The runtime owns that state, so a tool cannot change it
//! itself. Each tool validates its arguments and returns a [`BrainEffect`] beside the text for
//! the model, and the runtime performs the effect.
//!
//! Every tool here implements both [`Tool`](agent_plugin::Tool) and [`BrainTool`]. The model uses
//! the `Tool` view; the runtime uses [`BrainTool::execute_brain`] to reach the effect.

mod ask;
mod compact;
mod effect;
mod send;
mod spawn;
mod status;
mod stop;
mod wait;

pub use ask::AskTool;
pub use compact::CompactTool;
pub use effect::{AskKind, BrainEffect, BrainReply, BrainTool};
pub use send::SendTool;
pub use spawn::SpawnTool;
pub use status::StatusTool;
pub use stop::StopTool;
pub use wait::WaitTool;
