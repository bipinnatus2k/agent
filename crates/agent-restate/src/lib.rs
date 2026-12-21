//! The Conversation Virtual Object and the never-waiting Step machine on Restate.
//!
//! This crate is the runtime core. It turns the pure model of `agent-core`, the model seam of
//! `agent-model`, the plugin seam of `agent-plugin`, the tools of `agent-tools`, the execution
//! environments of `agent-hand` and the append-only archive of `agent-archive` into three Restate
//! services.
//!
//! # Services
//!
//! * [`Conversation`] (Virtual Object, key = Conversation id such as `"me"` or `"me/scout"`):
//!   exclusive handlers `init`, `submit`, `step` and `stop`; shared read-only handlers `status`
//!   and `entries`.
//! * [`HandWorker`] (Service): executes one Hand tool call against a local Hand and sends the
//!   result back to the Conversation.
//! * [`Asks`] (Virtual Object, key `"global"`): the single list of open Attentions.
//!
//! [`endpoint`] binds all three services into one Restate [`Endpoint`].
//!
//! # The never-waiting Step machine
//!
//! A Conversation runs at most one Run at a time, and a Run is a sequence of Steps. A `step`
//! invocation does one model think and dispatches or performs the tool calls the model asked
//! for, then returns. Nothing waits: Hand tool results, Child reports, human Answers and timers
//! arrive later through `submit`, which appends them and queues the next `step` when the
//! Conversation is unblocked.
//!
//! Inputs that arrive while a Step is running queue behind it because the object is exclusive;
//! that is the designed behaviour. A `Steer` message (`SubmitInput::Message { steer: true }`)
//! takes effect at the next Step; a Follow-up (`steer: false`) while a Run is active is kept in
//! bounded state and starts the next Run after the current one ends. At most one Attention, one
//! wait and one open call batch are tracked at a time; multiple tool calls in one Step are
//! processed in order.
//!
//! # State and the archive-first rule
//!
//! The full Transcript lives in `agent-archive`, outside Restate (ADR-0003). Restate object
//! state holds one bounded JSON value (`ConversationState`): the active Run, the model-visible
//! window (latest Checkpoint + kept entries + later entries), open Hand calls, the pending
//! Attention and Wait, Child names and queued Follow-ups. Every Entry is appended to the archive
//! before it enters state; ids (`e{sequence}`) and run ids (`r{first_sequence}`) are
//! deterministic, so replaying a handler after a crash re-appends identical records, which the
//! archive accepts idempotently.
//!
//! Run records are appended once with status `Active`. The archive rejects a Run record with the
//! same id and different content (`ConflictingAppend`), so a Run's terminal status (`Completed`,
//! `Stopped`, `Failed`) is recorded in Restate state (`last_run`) instead of being rewritten in
//! the archive.
//!
//! # Compaction
//!
//! Compaction is initiated by the agent through the `compact` Brain tool (ADR-0004) and must be
//! the only tool call of its Step. Its ToolResult is appended together with the Checkpoint: the
//! plan is computed over the window that already contains the compact ToolResult with its final
//! text, so the post-compaction window is `[Checkpoint] + kept entries` and the next model
//! request has no dangling tool call. A Turn context summary is requested only when
//! `plan.turn_context_required()` is true; with the runtime's empty retention request this does
//! not happen in practice, but the code path is implemented.
//!
//! # Stop
//!
//! `stop` cancels dispatched `HandWorker` invocations, appends a failed ToolResult (`"stopped"`)
//! for every tool call in the window that has no result yet (open Hand calls, a pending `ask` or
//! approval call, a pending `wait` call), clears pending bookkeeping, appends a `SystemNote` and
//! records the Run as `Stopped`.
//!
//! # SDK constraints this crate relies on
//!
//! * The `step` handler runs a model call inside `ctx.run`; the Rust SDK sends no keepalive while
//!   the closure runs, so `step` sets `inactivity_timeout = "10m"`, `abort_timeout = "1m"` and
//!   `ingress_private`. Other handlers keep server defaults.
//! * `ctx.run` closures cannot use the Restate context and must return a serializable value.
//!   `ModelReply` is not serializable, so the think and summarizer calls journal a private serde
//!   structure (`ModelReplyRecord`).
//! * State writes become visible to later invocations when the handler completes; handlers read
//!   state once, mutate it in memory, and write it back once before returning.
//! * Handler retries replay the journal; never-journaled side effects (archive appends, blob
//!   writes) are idempotent by deterministic ids/content references.
//! * Shared handlers (`status`, `entries`, `Asks::list`) are read-only and can read state while
//!   the exclusive handler runs.

mod asks;
mod compaction;
mod config;
mod conversation;
mod deps;
mod hand_worker;
mod hooks;
mod permissions;
mod prompt;
mod protocol;
mod schedule;
mod state;

use std::sync::Arc;

use restate_sdk::prelude::Endpoint;

pub use asks::{Asks, AsksClient, AsksIngressClient};
pub use config::{AgentProfile, ModelConfig, RuntimeConfig, TimeoutAnswer, describe_shell};
pub use conversation::{Conversation, ConversationClient, ConversationIngressClient};
pub use deps::{Deps, FixedModelProvider, GenaiModelProvider, ModelProvider};
pub use hand_worker::{HandWorker, HandWorkerClient, HandWorkerIngressClient};
pub use prompt::system_prompt;
pub use protocol::{
    AskRecord, AskResolution, InitRequest, PageReply, PageRequest, PendingAttentionInfo,
    StatusReply, StopAck, SubmitAck, SubmitInput, ToolRunRequest,
};
pub use schedule::{CronError, CronSchedule, ScheduledInput, next_due};

/// Builds the Restate endpoint binding the `Conversation` object, the `HandWorker` service and
/// the global `Asks` object, all sharing `deps`.
pub fn endpoint(deps: Arc<Deps>) -> Endpoint {
    let conversation = Conversation::new(Arc::clone(&deps));
    let hand_worker = HandWorker::new(Arc::clone(&deps));
    let asks = Asks::new();
    Endpoint::builder()
        .bind(conversation)
        .bind(hand_worker)
        .bind(asks)
        .build()
}
