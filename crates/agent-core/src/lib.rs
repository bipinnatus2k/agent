//! Pure data types and deterministic functions for an always-on Agent runtime.
//!
//! A Conversation is represented by one append-only, tree-shaped Transcript; a Run
//! contains Steps, while external results arrive as Inputs rather than waiting in a
//! Step. Compaction only changes model-facing context and never removes Entries.
//! Persistent types are JSON-serializable, and IDs are supplied by callers so the
//! runtime can use durable IDs while tests use deterministic counter IDs.
//! A tool result may also carry [`ImageRef`] values: the image bytes live in the archive while
//! the Transcript keeps only the reference, so a vision-capable model can be shown the image
//! without the Transcript growing by it.

pub mod compaction;
pub mod conversation;
pub mod ids;
pub mod image;
pub mod permissions;
pub mod status;
pub mod transcript;

pub use compaction::{
    CARRY_FORWARD_INSTRUCTION, CompactionError, CompactionPlan, KeepSpec, SummaryRequest,
    estimate_summary_tokens, plan_compaction, plan_compaction_with_policy,
};
pub use conversation::Conversation;
pub use ids::{
    AttentionId, ConversationId, EntryId, IdError, IdGenerator, OutputRef, RunId, ToolCallId,
};
pub use image::{ImageRef, ImageRefError};
pub use permissions::{PermissionRule, RuleError, RuleSet, Verdict, tighten_verdict};
pub use status::{Input, InputRouting, StepStatus, decide_step_status, route_input};
pub use transcript::{
    AnswerValue, AttentionKind, ContextEntry, DEFAULT_LARGE_OUTPUT_THRESHOLD,
    DEFAULT_OUTPUT_PREVIEW_BYTES, Entry, EntryKind, EntryMeta, IMAGE_CONTEXT_TOKEN_ALLOWANCE,
    ModelContext, Run, RunStatus, ToolCall, ToolOutput, ToolOutputPolicy, Transcript,
    TranscriptError, build_model_context, build_model_context_with_policy, can_compact_branch,
    estimate_context_tokens,
};
