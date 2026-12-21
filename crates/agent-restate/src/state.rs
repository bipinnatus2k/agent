//! Bounded Conversation working state and the pure helpers around it.
//!
//! The full Transcript lives in the archive. Restate object state keeps only one
//! [`ConversationState`] value: the active Run, the bounded context window, the calls and
//! waits that are currently outstanding, and a few facts about Children and pending Follow-ups.
//! Every function here that does not touch Restate is pure so it can be unit-tested directly.

use std::collections::HashSet;

use agent_archive::Archive;
use agent_core::{
    AnswerValue, AttentionId, AttentionKind, ConversationId, Entry, EntryId, EntryKind, EntryMeta,
    OutputRef, Run, RunId, RunStatus, ToolCallId, Transcript,
};
use agent_model::ImageResolver;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::protocol::{PendingAttentionInfo, StatusReply};

/// Object state key holding the single [`ConversationState`] JSON value.
pub(crate) const STATE_KEY: &str = "state";

/// An error raised while materialising the bounded window as an `agent-core` Transcript.
#[derive(Debug, Error)]
pub enum WindowError {
    /// The synthetic transcript could not be serialized or deserialized.
    #[error("failed to materialize the context window as a Transcript: {0}")]
    Json(#[from] serde_json::Error),
}

/// The currently active Run and how many Steps it has completed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveRun {
    /// Identifier of the active Run.
    pub id: RunId,
    /// Number of Steps that have thought in this Run.
    pub steps: u32,
}

/// The last Run that reached a terminal state, kept for observability.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FinishedRun {
    /// Identifier of the finished Run.
    pub run_id: RunId,
    /// Terminal status of the Run.
    pub status: RunStatus,
    /// Human-readable reason the Run ended.
    pub reason: String,
}

/// A dispatched Hand tool call whose result has not arrived yet.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenCall {
    /// Identifier of the model's tool call.
    pub call_id: ToolCallId,
    /// Name of the tool that was dispatched.
    pub tool_name: String,
    /// Invocation id of the `HandWorker` run that can be cancelled on stop.
    pub invocation_id: String,
}

/// An open Attention that is waiting for a human Answer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingAttention {
    /// Identifier of the Attention entry.
    pub attention_id: AttentionId,
    /// Identifier of the tool call whose result waits for the Answer.
    pub call_id: ToolCallId,
    /// Name of the tool that raised the Attention (`ask` or the approval-gated tool).
    pub tool_name: String,
    /// The question or approval prompt shown to the human.
    pub question: String,
    /// Whether the Attention wants free text or an approval.
    pub kind: AttentionKind,
    /// `false` for an `ask` tool call, `true` for an approval-gated Hand tool call.
    pub approval: bool,
    /// Final arguments JSON of an approval-gated Hand call; empty for `ask`.
    #[serde(default)]
    pub arguments: String,
    /// Name of the scheduled timeout timer, when the Attention can time out.
    #[serde(default)]
    pub timer_name: Option<String>,
}

/// A `wait` call waiting for Child reports and possibly a timeout timer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingWait {
    /// Identifier of the `wait` tool call.
    pub call_id: ToolCallId,
    /// Name of the `wait` tool.
    pub tool_name: String,
    /// Resolved Child Conversation ids being waited on.
    pub targets: Vec<ConversationId>,
    /// Name of the scheduled timeout timer, when one was requested.
    #[serde(default)]
    pub timer_name: Option<String>,
    /// Timeout in seconds that was requested, when any.
    #[serde(default)]
    pub timeout_seconds: Option<u64>,
}

/// Bounded working state stored in the Conversation's Restate object state.
///
/// The full Transcript is never stored here; only the model-visible window since the latest
/// Checkpoint and the bookkeeping needed to resume.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct ConversationState {
    /// Working root override for this Conversation, or `None` for the runtime default.
    pub root: Option<String>,
    /// The active Run, if any.
    pub current_run: Option<ActiveRun>,
    /// The last finished Run, if any.
    pub last_run: Option<FinishedRun>,
    /// Sequence number the next appended Entry will receive.
    pub next_sequence: u64,
    /// Identifier of the last appended Entry, used as the parent of the next Entry.
    pub head: Option<EntryId>,
    /// Model-visible context window: latest Checkpoint (if any), kept entries, then later entries.
    pub window: Vec<Entry>,
    /// Dispatched Hand tool calls still waiting for their results.
    pub open_calls: Vec<OpenCall>,
    /// Pending Attention waiting for a human Answer.
    pub pending_attention: Option<PendingAttention>,
    /// Pending `wait` tool call waiting for Child reports or a timeout.
    pub pending_wait: Option<PendingWait>,
    /// Names of Children this Conversation spawned.
    pub children: Vec<String>,
    /// Follow-up message texts queued while a Run was active.
    pub follow_ups: Vec<String>,
}

impl ConversationState {
    /// Returns whether the Conversation is idle (no active Run).
    pub(crate) fn is_idle(&self) -> bool {
        self.current_run.is_none()
    }
}

/// How a `Message` Input relates to the Conversation's current Run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MessageRoute {
    /// No Run is active: the message starts a new Run.
    NewRun,
    /// A Run is active and the message is a Steer for the next Step.
    Steer,
    /// A Run is active and the message is a Follow-up for the next Run.
    FollowUp,
}

/// Decides what a `Message` Input does, given whether a Run is active and the `steer` flag.
pub(crate) fn route_message(state: &ConversationState, steer: bool) -> MessageRoute {
    if state.current_run.is_none() {
        MessageRoute::NewRun
    } else if steer {
        MessageRoute::Steer
    } else {
        MessageRoute::FollowUp
    }
}

/// Builds a [`StatusReply`] from the bounded state.
pub(crate) fn status_reply(state: &ConversationState, conversation_key: &str) -> StatusReply {
    let (status, text) = match &state.current_run {
        None => ("idle".to_owned(), "idle".to_owned()),
        Some(run) => {
            if let Some(attention) = &state.pending_attention {
                (
                    "waiting_human".to_owned(),
                    format!("waiting for a human: {}", attention.question),
                )
            } else if let Some(wait) = &state.pending_wait {
                let labels = wait
                    .targets
                    .iter()
                    .map(|target| target_label(target, conversation_key))
                    .collect::<Vec<_>>()
                    .join(", ");
                (
                    "waiting_children".to_owned(),
                    format!("waiting for children: {labels}"),
                )
            } else if state.open_calls.is_empty() {
                (
                    "running".to_owned(),
                    format!("running step {} of a run", run.steps),
                )
            } else {
                (
                    "running".to_owned(),
                    format!(
                        "running step {} of a run (waiting for {} tool result(s))",
                        run.steps,
                        state.open_calls.len()
                    ),
                )
            }
        }
    };
    let pending_attention =
        state
            .pending_attention
            .as_ref()
            .map(|attention| PendingAttentionInfo {
                id: attention.attention_id.clone(),
                question: attention.question.clone(),
            });
    StatusReply {
        text,
        run_id: state
            .current_run
            .as_ref()
            .map(|run| run.id.as_str().to_owned()),
        step: state.current_run.as_ref().map_or(0, |run| run.steps),
        status,
        pending_attention,
    }
}

/// Returns the display name of a target Conversation relative to `own_id`.
///
/// A Child id `"{own_id}/{name}"` is shown as `name`; any other id is shown as-is.
pub(crate) fn target_label(id: &ConversationId, own_id: &str) -> String {
    let prefix = format!("{own_id}/");
    id.as_str()
        .strip_prefix(&prefix)
        .map_or_else(|| id.as_str().to_owned(), str::to_owned)
}

/// Resolves a tool target name to a Conversation id.
///
/// A name matching one of this Conversation's Children resolves to `"{own}/{name}"`; anything
/// else is treated as an absolute Conversation id.
pub(crate) fn resolve_target_id(
    own: &ConversationId,
    state: &ConversationState,
    target: &str,
) -> Option<ConversationId> {
    let raw = if state.children.iter().any(|name| name == target) {
        format!("{}/{}", own.as_str(), target)
    } else {
        target.to_owned()
    };
    ConversationId::new(raw).ok()
}

/// Resolves a list of target names, failing when any name cannot form a Conversation id.
pub(crate) fn resolve_target_ids(
    own: &ConversationId,
    state: &ConversationState,
    targets: &[String],
) -> Option<Vec<ConversationId>> {
    targets
        .iter()
        .map(|target| resolve_target_id(own, state, target))
        .collect()
}

/// Returns the Parent id of a Conversation id, if it has one.
///
/// A Conversation is a Child exactly when its id contains `/`; its Parent is the part before the
/// last `/`.
pub(crate) fn parent_of(conversation: &ConversationId) -> Option<ConversationId> {
    let (parent, _) = conversation.as_str().rsplit_once('/')?;
    if parent.is_empty() {
        None
    } else {
        ConversationId::new(parent).ok()
    }
}

/// Returns whether a `ChildReported` entry for `child_id` appears in the window.
pub(crate) fn is_child_reported(window: &[Entry], child_id: &ConversationId) -> bool {
    window.iter().any(|entry| {
        matches!(
            entry.kind(),
            EntryKind::ChildReported { child_id: reported, .. } if reported == child_id
        )
    })
}

/// Returns whether all waited-on Children have reported in the window.
pub(crate) fn all_targets_reported(window: &[Entry], targets: &[ConversationId]) -> bool {
    targets
        .iter()
        .all(|target| is_child_reported(window, target))
}

/// Returns the tool calls of the window that do not yet have a ToolResult, in call order.
///
/// Used by `stop` (and by a self-stop Brain effect) to append a failed ToolResult for every call
/// that will never receive one, so the transcript never has a dangling tool call.
pub(crate) fn unresolved_tool_calls(window: &[Entry]) -> Vec<(ToolCallId, String)> {
    let mut resolved: HashSet<ToolCallId> = HashSet::new();
    for entry in window {
        if let EntryKind::ToolResult { call_id, .. } = entry.kind() {
            resolved.insert(call_id.clone());
        }
    }
    let mut seen: HashSet<ToolCallId> = HashSet::new();
    let mut unresolved = Vec::new();
    for entry in window {
        if let EntryKind::AssistantMessage { tool_calls, .. } = entry.kind() {
            for call in tool_calls {
                if !resolved.contains(call.call_id()) && seen.insert(call.call_id().clone()) {
                    unresolved.push((call.call_id().clone(), call.name().to_owned()));
                }
            }
        }
    }
    unresolved
}

/// Returns the text recorded for an `ask` tool's ToolResult from a human Answer.
pub(crate) fn answer_text(value: &AnswerValue) -> String {
    match value {
        AnswerValue::Text(text) => text.clone(),
        AnswerValue::Approved => "approved".to_owned(),
        AnswerValue::Rejected => "rejected".to_owned(),
    }
}

/// Builds the post-compaction window: the new Checkpoint followed by the kept entries.
pub(crate) fn apply_compaction_window(
    checkpoint: &Entry,
    kept_ids: &[EntryId],
    old_window: &[Entry],
) -> Vec<Entry> {
    let mut new_window = Vec::with_capacity(1 + kept_ids.len());
    new_window.push(checkpoint.clone());
    for kept_id in kept_ids {
        if let Some(entry) = old_window.iter().find(|entry| entry.meta().id() == kept_id) {
            new_window.push(entry.clone());
        }
    }
    new_window
}

/// Materialises the bounded window as an `agent-core` [`Transcript`].
///
/// The window is one linear branch (the runtime never creates second branches): the first entry
/// becomes the root (`parent = None`) and each following entry's parent is the previous one.
/// Entry ids, sequences and run ids are preserved. One [`Run`] record is emitted for every run id
/// present in the window; the active run is marked `Active`, the others `Completed`.
pub(crate) fn materialize_window(
    window: &[Entry],
    active_run: Option<&RunId>,
) -> Result<Transcript, WindowError> {
    #[derive(Serialize)]
    struct WindowParts {
        runs: Vec<Run>,
        entries: Vec<Entry>,
    }

    let mut run_ids: Vec<RunId> = Vec::new();
    for entry in window {
        if !run_ids.iter().any(|id| id == entry.meta().run_id()) {
            run_ids.push(entry.meta().run_id().clone());
        }
    }
    let runs = run_ids
        .into_iter()
        .map(|id| {
            let status = if active_run == Some(&id) {
                RunStatus::Active
            } else {
                RunStatus::Completed
            };
            Run::new(id, status, None)
        })
        .collect();

    let mut entries = Vec::with_capacity(window.len());
    let mut previous_id: Option<EntryId> = None;
    for entry in window {
        let meta = EntryMeta::new(
            entry.meta().id().clone(),
            previous_id.clone(),
            entry.meta().run_id().clone(),
            entry.meta().sequence(),
        );
        previous_id = Some(entry.meta().id().clone());
        entries.push(Entry::new_with_images(
            meta,
            entry.kind().clone(),
            entry.tool_images().to_vec(),
        ));
    }

    let parts = WindowParts { runs, entries };
    let value = serde_json::to_value(&parts)?;
    let transcript = serde_json::from_value(value)?;
    Ok(transcript)
}

/// An [`ImageResolver`] that loads image bytes from the archive by their output reference.
pub(crate) struct ArchiveImageResolver<'a> {
    archive: &'a Archive,
}

impl<'a> ArchiveImageResolver<'a> {
    /// Creates a resolver backed by `archive`.
    pub(crate) fn new(archive: &'a Archive) -> Self {
        Self { archive }
    }
}

impl ImageResolver for ArchiveImageResolver<'_> {
    fn resolve(&self, reference: &OutputRef) -> Option<Vec<u8>> {
        self.archive.load_blob(reference).ok().flatten()
    }
}

/// Helper to construct an `EntryMeta` for the next entry of `state` under `run_id`.
pub(crate) fn next_meta(
    state: &ConversationState,
    run_id: &RunId,
) -> Result<EntryMeta, agent_core::IdError> {
    let sequence = state.next_sequence;
    let id = EntryId::new(format!("e{sequence}"))?;
    Ok(EntryMeta::new(
        id,
        state.head.clone(),
        run_id.clone(),
        sequence,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::{
        EntryKind, ImageRef, KeepSpec, OutputRef, RunId, ToolCall, ToolOutput, build_model_context,
        build_model_context_with_policy, plan_compaction,
    };
    use agent_model::{NoImages, build_request_with_images};

    fn id(value: &str) -> EntryId {
        EntryId::new(value).expect("entry id")
    }

    fn run(value: &str) -> RunId {
        RunId::new(value).expect("run id")
    }

    fn cid(value: &str) -> ConversationId {
        ConversationId::new(value).expect("conversation id")
    }

    fn call(value: &str) -> ToolCallId {
        ToolCallId::new(value).expect("call id")
    }

    fn user(seq: u64, parent: Option<&str>, run_id: &str, text: &str) -> Entry {
        Entry::new(
            EntryMeta::new(id(&format!("e{seq}")), parent.map(id), run(run_id), seq),
            EntryKind::UserMessage {
                text: text.to_owned(),
            },
        )
    }

    fn assistant(seq: u64, parent: Option<&str>, run_id: &str, text: &str) -> Entry {
        Entry::new(
            EntryMeta::new(id(&format!("e{seq}")), parent.map(id), run(run_id), seq),
            EntryKind::AssistantMessage {
                text: text.to_owned(),
                reasoning: None,
                tool_calls: Vec::new(),
            },
        )
    }

    fn assistant_call(
        seq: u64,
        parent: Option<&str>,
        run_id: &str,
        call_id: &str,
        name: &str,
        arguments: &str,
    ) -> Entry {
        Entry::new(
            EntryMeta::new(id(&format!("e{seq}")), parent.map(id), run(run_id), seq),
            EntryKind::AssistantMessage {
                text: String::new(),
                reasoning: None,
                tool_calls: vec![ToolCall::new(call(call_id), name, arguments)],
            },
        )
    }

    fn tool_result(
        seq: u64,
        parent: Option<&str>,
        run_id: &str,
        call_id: &str,
        tool_name: &str,
        text: &str,
    ) -> Entry {
        Entry::new(
            EntryMeta::new(id(&format!("e{seq}")), parent.map(id), run(run_id), seq),
            EntryKind::tool_result(
                call(call_id),
                tool_name,
                ToolOutput::Inline {
                    text: text.to_owned(),
                },
                false,
            ),
        )
    }

    fn checkpoint(
        seq: u64,
        parent: Option<&str>,
        run_id: &str,
        summary: &str,
        summarized: Vec<&str>,
        kept: Vec<&str>,
    ) -> Entry {
        Entry::new(
            EntryMeta::new(id(&format!("e{seq}")), parent.map(id), run(run_id), seq),
            EntryKind::Checkpoint {
                summary: summary.to_owned(),
                summarized_entries: summarized.into_iter().map(id).collect(),
                kept_entries: kept.into_iter().map(id).collect(),
                turn_context: None,
            },
        )
    }

    fn temp_directory(label: &str) -> std::path::PathBuf {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let unique = format!(
            "agent-restate-state-{label}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        );
        let path = std::env::temp_dir().join(unique);
        std::fs::create_dir_all(&path).expect("create temp dir");
        path
    }

    #[test]
    fn message_routing_depends_on_run_state_and_steer_flag() {
        let mut idle = ConversationState::default();
        assert_eq!(route_message(&idle, false), MessageRoute::NewRun);
        assert_eq!(route_message(&idle, true), MessageRoute::NewRun);
        idle.current_run = Some(ActiveRun {
            id: run("r0"),
            steps: 1,
        });
        assert_eq!(route_message(&idle, true), MessageRoute::Steer);
        assert_eq!(route_message(&idle, false), MessageRoute::FollowUp);
    }

    #[test]
    fn status_describes_idle_running_human_and_children() {
        let mut state = ConversationState::default();
        let reply = status_reply(&state, "me");
        assert_eq!(reply.status, "idle");
        assert_eq!(reply.text, "idle");
        assert_eq!(reply.step, 0);
        assert!(reply.run_id.is_none());

        state.current_run = Some(ActiveRun {
            id: run("r0"),
            steps: 3,
        });
        let reply = status_reply(&state, "me");
        assert_eq!(reply.status, "running");
        assert_eq!(reply.text, "running step 3 of a run");
        assert_eq!(reply.run_id.as_deref(), Some("r0"));

        state.open_calls.push(OpenCall {
            call_id: call("c1"),
            tool_name: "shell".to_owned(),
            invocation_id: "inv-1".to_owned(),
        });
        let reply = status_reply(&state, "me");
        assert_eq!(
            reply.text,
            "running step 3 of a run (waiting for 1 tool result(s))"
        );

        state.pending_attention = Some(PendingAttention {
            attention_id: AttentionId::new("attn-4").expect("id"),
            call_id: call("c2"),
            tool_name: "ask".to_owned(),
            question: "Which colour?".to_owned(),
            kind: AttentionKind::Question,
            approval: false,
            arguments: String::new(),
            timer_name: None,
        });
        let reply = status_reply(&state, "me");
        assert_eq!(reply.status, "waiting_human");
        assert_eq!(reply.text, "waiting for a human: Which colour?");
        let info = reply.pending_attention.expect("attention info");
        assert_eq!(info.id.as_str(), "attn-4");
        assert_eq!(info.question, "Which colour?");

        state.pending_attention = None;
        state.pending_wait = Some(PendingWait {
            call_id: call("c3"),
            tool_name: "wait".to_owned(),
            targets: vec![cid("me/a"), cid("me/b"), cid("other")],
            timer_name: None,
            timeout_seconds: None,
        });
        let reply = status_reply(&state, "me");
        assert_eq!(reply.status, "waiting_children");
        assert_eq!(reply.text, "waiting for children: a, b, other");
    }

    #[test]
    fn targets_resolve_children_and_absolute_ids() {
        let mut state = ConversationState::default();
        state.children.push("scout".to_owned());
        let own = cid("me");
        assert_eq!(
            resolve_target_id(&own, &state, "scout"),
            Some(cid("me/scout"))
        );
        assert_eq!(
            resolve_target_id(&own, &state, "other/agent"),
            Some(cid("other/agent"))
        );
        assert_eq!(resolve_target_id(&own, &state, ""), None);
        assert_eq!(
            resolve_target_ids(&own, &state, &["scout".to_owned(), "x".to_owned()]),
            Some(vec![cid("me/scout"), cid("x")])
        );
        assert_eq!(target_label(&cid("me/scout"), "me"), "scout");
        assert_eq!(target_label(&cid("other"), "me"), "other");
    }

    #[test]
    fn parent_is_derived_from_the_last_slash() {
        assert_eq!(parent_of(&cid("me")), None);
        assert_eq!(parent_of(&cid("me/scout")), Some(cid("me")));
        assert_eq!(parent_of(&cid("me/a/b")), Some(cid("me/a")));
        assert_eq!(parent_of(&cid("/leading")), None);
    }

    #[test]
    fn reported_children_are_read_from_the_window() {
        let window = vec![Entry::new(
            EntryMeta::new(id("e0"), None, run("r0"), 0),
            EntryKind::ChildReported {
                child_id: cid("me/a"),
                report: "done".to_owned(),
            },
        )];
        assert!(is_child_reported(&window, &cid("me/a")));
        assert!(!is_child_reported(&window, &cid("me/b")));
        assert!(all_targets_reported(&window, &[cid("me/a")]));
        assert!(!all_targets_reported(&window, &[cid("me/a"), cid("me/b")]));
    }

    #[test]
    fn unresolved_calls_lists_only_calls_without_results() {
        let window = vec![
            assistant_call(0, None, "r0", "c1", "shell", "{}"),
            tool_result(1, Some("e0"), "r0", "c1", "shell", "ok"),
            assistant_call(2, Some("e1"), "r0", "c2", "wait", "{}"), // make a second assistant
            assistant_call(3, Some("e2"), "r0", "c3", "ask", "{}"),
        ];
        let unresolved = unresolved_tool_calls(&window);
        assert_eq!(
            unresolved,
            vec![
                (call("c2"), "wait".to_owned()),
                (call("c3"), "ask".to_owned())
            ]
        );
    }

    #[test]
    fn answer_text_maps_all_answer_values() {
        assert_eq!(answer_text(&AnswerValue::Approved), "approved");
        assert_eq!(answer_text(&AnswerValue::Rejected), "rejected");
        assert_eq!(answer_text(&AnswerValue::Text("blue".to_owned())), "blue");
    }

    #[test]
    fn materialize_linearizes_the_window_and_builds_a_valid_request() {
        let window = vec![
            user(0, None, "r0", "hello"),
            assistant_call(1, Some("e0"), "r0", "c1", "shell", r#"{"command":"ls"}"#),
            tool_result(2, Some("e1"), "r0", "c1", "shell", "file.txt"),
        ];
        let transcript = materialize_window(&window, Some(&run("r0"))).expect("transcript");
        let leaf = transcript
            .entries()
            .last()
            .expect("leaf")
            .meta()
            .id()
            .clone();
        let context = build_model_context(&transcript, &leaf).expect("context");
        assert_eq!(context.entries().len(), 3);
        assert_eq!(transcript.entries()[0].meta().parent_id(), None);
        assert_eq!(transcript.entries()[1].meta().parent_id(), Some(&id("e0")));
        let request =
            build_request_with_images(&context, "system", &[], Default::default(), &NoImages)
                .expect("request");
        assert_eq!(request.messages().len(), 3);
        assert_eq!(request.messages()[0].text(), Some("hello"));
        assert!(!request.messages()[1].tool_calls().is_empty());
        assert!(request.messages()[2].as_tool_result().is_some());
    }

    #[test]
    fn window_with_checkpoint_kept_and_after_entries_builds_a_valid_request() {
        // The window order is: checkpoint, kept verbatim entries, then entries after it.
        let window = vec![
            checkpoint(
                1,
                None,
                "r0",
                "summary of the old work",
                vec!["e0"],
                vec!["e2", "e3"],
            ),
            assistant_call(2, Some("e1"), "r1", "c1", "read", r#"{"path":"a.txt"}"#),
            tool_result(3, Some("e2"), "r1", "c1", "read", "contents"),
            user(4, Some("e3"), "r1", "and now?"),
        ];
        let transcript = materialize_window(&window, Some(&run("r1"))).expect("transcript");
        let leaf = transcript
            .entries()
            .last()
            .expect("leaf")
            .meta()
            .id()
            .clone();
        let context = build_model_context(&transcript, &leaf).expect("context");
        assert_eq!(context.checkpoint(), Some(&id("e1")));
        let ids: Vec<&str> = context.entries().iter().map(|e| e.id().as_str()).collect();
        assert_eq!(ids, vec!["e1", "e2", "e3", "e4"]);
        let request =
            build_request_with_images(&context, "system", &[], Default::default(), &NoImages)
                .expect("request");
        assert_eq!(request.messages().len(), 4);
        let summary = request.messages()[0].text().expect("summary text");
        assert!(summary.contains("summary of the old work"));
        assert!(!request.messages()[1].tool_calls().is_empty());
        assert!(request.messages()[2].as_tool_result().is_some());
        assert_eq!(request.messages()[3].text(), Some("and now?"));
    }

    #[test]
    fn compaction_over_the_window_leaves_only_a_checkpoint_context() {
        // The assistant compact call and its ToolResult are the last two entries.
        let window = vec![
            user(0, None, "r0", "hello"),
            assistant(1, Some("e0"), "r0", "hi"),
            user(2, Some("e1"), "r1", "do work"),
            assistant_call(3, Some("e2"), "r1", "c1", "compact", r#"{"keep":"all"}"#),
            tool_result(4, Some("e3"), "r1", "c1", "compact", "compacted 5 entries"),
        ];
        let transcript = materialize_window(&window, Some(&run("r1"))).expect("transcript");
        let leaf = id("e4");
        let keep = KeepSpec::new(Vec::new(), "all");
        let plan = plan_compaction(&transcript, &leaf, &keep).expect("plan");
        assert_eq!(plan.summarized_entries().len(), 5);
        assert!(plan.kept_verbatim_entries().is_empty());

        let checkpoint_entry = Entry::new(
            EntryMeta::new(id("e5"), Some(id("e4")), run("r1"), 5),
            EntryKind::Checkpoint {
                summary: "the summary".to_owned(),
                summarized_entries: plan.summarized_entries().to_vec(),
                kept_entries: plan.kept_verbatim_entries().to_vec(),
                turn_context: None,
            },
        );
        let new_window =
            apply_compaction_window(&checkpoint_entry, plan.kept_verbatim_entries(), &window);
        assert_eq!(new_window.len(), 1);
        let transcript = materialize_window(&new_window, Some(&run("r1"))).expect("transcript");
        let context = build_model_context(&transcript, &id("e5")).expect("context");
        assert_eq!(context.entries().len(), 1);
        assert!(matches!(
            context.entries()[0].kind(),
            EntryKind::Checkpoint { .. }
        ));
        let request =
            build_request_with_images(&context, "system", &[], Default::default(), &NoImages)
                .expect("post-compaction request has no dangling tool call");
        assert_eq!(request.messages().len(), 1);
        assert!(
            request.messages()[0]
                .text()
                .expect("summary text")
                .contains("the summary")
        );
    }

    #[test]
    fn archive_image_resolver_loads_tool_result_images() {
        let dir = temp_directory("images");
        let archive = Archive::open(&dir).expect("archive");
        let bytes = vec![0x89, 0x50, 0x4e, 0x47];
        let reference = Archive::content_reference(&bytes).expect("reference");
        archive.store_blob(&reference, &bytes).expect("store blob");
        let image = ImageRef::new(reference, "image/png", bytes.len()).expect("image ref");

        let window = vec![
            assistant_call(0, None, "r0", "c1", "read", r#"{"path":"a.png"}"#),
            Entry::tool_result_with_images(
                EntryMeta::new(id("e1"), Some(id("e0")), run("r0"), 1),
                call("c1"),
                "read",
                ToolOutput::Inline {
                    text: "an image".to_owned(),
                },
                vec![image],
                false,
            ),
        ];
        let transcript = materialize_window(&window, Some(&run("r0"))).expect("transcript");
        let context = build_model_context(&transcript, &id("e1")).expect("context");
        let resolver = ArchiveImageResolver::new(&archive);
        let request =
            build_request_with_images(&context, "system", &[], Default::default(), &resolver)
                .expect("request");
        let tool_message = request.messages()[1]
            .as_tool_result()
            .expect("tool message");
        assert_eq!(tool_message.images().len(), 1);
        assert_eq!(tool_message.images()[0].data(), bytes.as_slice());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn policy_externalization_is_handled_before_materialization() {
        // A large inline ToolResult is transformed by build_model_context's policy; the window
        // itself can hold a preview-shaped External output without failing.
        let policy = agent_core::ToolOutputPolicy::default();
        let big = "x".repeat(policy.large_output_threshold() + 10);
        let reference = OutputRef::new("sha256:test").expect("reference");
        let (output, full) = ToolOutput::from_text(big, reference, policy);
        assert!(output.is_external());
        assert!(full.is_some());
        let entry = Entry::new(
            EntryMeta::new(id("e1"), None, run("r0"), 0),
            EntryKind::tool_result(call("c1"), "shell", output, false),
        );
        let window = vec![entry];
        let transcript = materialize_window(&window, Some(&run("r0"))).expect("transcript");
        let context =
            build_model_context_with_policy(&transcript, &id("e1"), policy).expect("context");
        assert_eq!(context.entries().len(), 1);
    }

    #[test]
    fn a_raised_threshold_keeps_existing_external_outputs_visible() {
        // An entry externalized under the old threshold stays visible as its preview after the
        // configured threshold is raised (the old External entry would otherwise be "invalid").
        let old_policy = agent_core::ToolOutputPolicy::new(100, 1024);
        let text = "y".repeat(200);
        let reference = OutputRef::new("sha256:raised").expect("reference");
        let (output, _) = ToolOutput::from_text(text, reference, old_policy);
        assert!(output.is_external());
        let entry = Entry::new(
            EntryMeta::new(id("e1"), None, run("r0"), 0),
            EntryKind::tool_result(call("c1"), "shell", output.clone(), false),
        );
        let window = vec![entry];
        let transcript = materialize_window(&window, Some(&run("r0"))).expect("transcript");
        let raised = agent_core::ToolOutputPolicy::new(4096, 1024);
        let context =
            build_model_context_with_policy(&transcript, &id("e1"), raised).expect("context");
        assert_eq!(context.entries().len(), 1);
        assert_eq!(
            context.entries()[0].kind(),
            &EntryKind::tool_result(call("c1"), "shell", output, false)
        );
    }
}
