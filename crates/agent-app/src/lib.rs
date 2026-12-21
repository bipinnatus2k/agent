//! The `agent` application crate: configuration, runtime mapping and CLI helpers.
//!
//! This crate has two parts:
//!
//! * [`config`] loads and validates `agent.toml` into a layered [`config::Config`].
//! * [`runtime`] maps that configuration onto the Restate runtime's
//!   [`agent_restate::RuntimeConfig`] and provides the pure helpers the CLI uses to parse
//!   answers and format transcript entries.
//!
//! The `agent` binary in `src/main.rs` is a thin clap front end over these modules. The
//! library is deliberately free of I/O in [`runtime`] so its mapping and formatting logic can
//! be unit-tested without a network or a Restate server.

pub mod config;
pub mod maintenance;
pub mod runtime;
pub mod scheduler;
