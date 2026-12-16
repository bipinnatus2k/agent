//! The seam between the Agent runtime and model providers.
//!
//! A Step asks a model for one complete reply: [`build_request`] turns the runtime's
//! [`agent_core::ModelContext`] plus tools and prompt text into a provider-neutral
//! [`ModelRequest`], a [`Model`] implementation calls the provider, and the resulting
//! [`ModelReply`] is converted back into `agent-core` data by the runtime.
//!
//! # `agent-core` types are the currency
//!
//! The request and reply carry [`agent_core::ToolCall`] unchanged, so a reply can be appended to
//! a Transcript without translation, and tool arguments keep the exact string the model
//! produced. Tool results are read from `agent_core::ToolOutput::visible_text`, so a large output
//! reaches the model as its preview plus reference. No provider type appears in [`Model`],
//! [`ModelRequest`], or [`ModelReply`]; the `genai` adapter's conversions are the only place
//! that sees provider types.
//!
//! Images a tool returned are carried by reference in the Transcript and resolved to bytes
//! through an [`ImageResolver`] when [`build_request_with_images`] builds a request. A missing
//! image is described in the tool message text, never silently dropped.
//!
//! # Progress deltas are not durable
//!
//! A provider may stream text and reasoning deltas while it composes a reply. Those deltas are
//! reported through [`ProgressSink`] as a best-effort display side channel: sending never blocks,
//! a full or dropped receiver simply loses deltas, and a caller must not treat a lost delta as a
//! failure. Only the complete [`ModelReply`] returned by [`Model::complete`] is durable, and it is
//! the only thing a Step should record.
//!
//! # Testing
//!
//! [`ScriptedModel`] is a public test double for other crates: it hands out prepared replies in
//! order and records the requests it received. Nothing in this crate contacts a real model in
//! its own tests.

#![warn(missing_docs)]

pub mod build;
pub mod error;
pub mod genai;
pub mod image;
pub mod model;
pub mod progress;
pub mod reply;
pub mod request;
pub mod scripted;

pub use build::{build_request, build_request_with_images};
pub use error::ModelError;
pub use genai::{GenaiConfig, GenaiModel};
pub use image::{ImageResolver, NoImages};
pub use model::Model;
pub use progress::{ProgressEvent, ProgressSink};
pub use reply::{ModelReply, StopReason, Usage};
pub use request::{
    ImageContent, Limits, Message, MessageRole, ModelRequest, ToolDefinition, ToolResultMessage,
};
pub use scripted::ScriptedModel;
