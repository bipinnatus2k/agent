//! The `Conversation` Virtual Object and the never-waiting Step machine.
//!
//! # Shape
//!
//! A Conversation is a Restate Virtual Object keyed by its Conversation id (for example `"me"` or
//! `"me/scout"`). Its exclusive handlers are `init`, `submit`, `step` and `stop`; its shared
//! read-only handlers are `status` and `entries`. At most one Run is active at a time, and a Run
//! is a sequence of Steps.
//!
//! A Step invocation does one model think and dispatches or performs the tool calls it asked
//! for, then returns. Nothing waits: Hand tool results, Child reports, human Answers and timers
//! arrive later as new Inputs through `submit`, and each Input that unblocks the Conversation
//! sends a fresh `step` invocation (fire-and-forget, through the object client). The only waiting
//! done inside a handler is a durable request-response call to another object's shared `status`
//! handler, or the journaled model `ctx.run`, both bounded by the configured timeouts.
//!
//! # Archive first
//!
//! Every Entry is appended to the archive before it enters the bounded state window. Appends use
//! deterministic ids (`e{sequence}`) and sequences (`next_sequence`), so a handler replay after a
//! crash re-appends identical records, which the archive treats as an idempotent no-op. Run
//! records (`r{start_sequence}`) are appended once with status `Active`: the archive rejects a
//! Run record with the same id and different content, so the terminal status of a Run is kept in
//! Restate state (`last_run`) rather than rewritten in the archive.
//!
//! # The bounded window
//!
//! [`ConversationState::window`] holds what the model sees: the latest Checkpoint (if any)
//! followed by kept entries and entries appended after the Checkpoint. Before each model call the
//! window is materialized as a linear `agent-core` `Transcript` (parents rebuilt in window order),
//! passed through `build_model_context`, and turned into a `ModelRequest` with the archive-backed
//! image resolver.
//!
//! # Compaction ordering
//!
//! `compact` must be the only tool call of its Step. Its ToolResult and the Checkpoint are
//! appended together after the summary is produced (the plan is computed over the window that
//! includes the compact ToolResult with its final text, so the post-compaction window contains no
//! dangling tool call). The window is then replaced by `[Checkpoint] + kept entries`.
//!
//! # Stop and dangling calls
//!
//! `stop` cancels dispatched `HandWorker` invocations and appends a failed ToolResult (`"stopped"`)
//! for every call in the window that has no result yet: open Hand calls, a pending `ask` or
//! approval call, and a pending `wait` call. The transcript therefore never has an assistant tool
//! call without a result.
//!
//! # `ModelReply` is not serializable
//!
//! `ctx.run` requires a serde-serializable output. The model call is wrapped in [`ModelReplyRecord`]
//! (our own serde struct), converted to and from `agent_model::ModelReply`.

use std::sync::Arc;
use std::time::Duration;

use agent_archive::{Archive, ArchiveError};
use agent_core::{
    AnswerValue, AttentionId, AttentionKind, ConversationId, Entry, EntryId, EntryKind, EntryMeta,
    ImageRef, KeepSpec, Run, RunId, RunStatus, ToolCall, ToolCallId, ToolOutput, ToolOutputPolicy,
    Verdict, build_model_context_with_policy, plan_compaction_with_policy,
};
use agent_model::{
    Model, ModelError, ModelReply, ModelRequest, ProgressSink, StopReason,
    build_request_with_images,
};
use agent_plugin::{ToolCallRequest, ToolCallResponse};
use agent_tools::{AskKind, BrainEffect, BrainReply};
use restate_sdk::prelude::*;
use serde::{Deserialize, Serialize};

use crate::asks::AsksClient;
use crate::config::{TimeoutAnswer, path_to_string};
use crate::deps::Deps;
use crate::hand_worker::HandWorkerClient;
use crate::hooks::{apply_after_tool_hooks, notify_before_request, notify_run_end};
use crate::permissions::evaluate_permission;
use crate::protocol::{
    AskRecord, AskResolution, InitRequest, PageReply, PageRequest, StatusReply, StopAck, SubmitAck,
    SubmitInput, ToolRunRequest,
};
use crate::state::{
    ActiveRun, ArchiveImageResolver, ConversationState, FinishedRun, MessageRoute, OpenCall,
    PendingAttention, PendingWait, STATE_KEY, WindowError, all_targets_reported, answer_text,
    apply_compaction_window, materialize_window, parent_of, resolve_target_id, resolve_target_ids,
    route_message, status_reply, target_label, unresolved_tool_calls,
};

/// The object key of the single global `Asks` object.
const ASKS_KEY: &str = "global";

/// A model reply in a serde form that `ctx.run` can journal.
///
/// `agent_model::ModelReply` is not serializable, so a model call journals this structure and the
/// Step converts it back into the fields it needs.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ModelReplyRecord {
    text: String,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    tool_calls: Vec<ToolCall>,
    usage: ModelUsageRecord,
    stop: String,
}

/// Token usage in the journaled model reply record.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
struct ModelUsageRecord {
    input_tokens: u32,
    output_tokens: u32,
    cached_input_tokens: Option<u32>,
}

/// Whether the Step should keep processing or has ended early.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EffectFlow {
    /// Continue processing the remaining tool calls of this Step.
    Continue,
    /// The Step has ended the Run (self-stop or a failed compaction) and must return.
    StopStep,
}

/// The Conversation Virtual Object.
///
/// Holds the shared [`Deps`] so every handler can reach the archive, configuration, model
/// provider and plugin registry.
pub struct Conversation {
    deps: Arc<Deps>,
}

impl Conversation {
    /// Creates the Conversation service with the shared dependencies.
    pub fn new(deps: Arc<Deps>) -> Self {
        Self { deps }
    }
}

#[object]
impl Conversation {
    /// Initializes a fresh Conversation with an optional working root override.
    ///
    /// Idempotent: when state already exists nothing is changed.
    #[handler]
    async fn init(&self, ctx: ObjectContext<'_>, request: Json<InitRequest>) -> HandlerResult<()> {
        let existing = ctx.get::<Json<ConversationState>>(STATE_KEY).await?;
        if existing.is_none() {
            let state = ConversationState {
                root: request.into_inner().root,
                ..ConversationState::default()
            };
            ctx.set(STATE_KEY, Json(state));
        }
        Ok(())
    }

    /// Delivers one Input to the Conversation: a message, a tool result, a Child report, a human
    /// Answer or a timer.
    ///
    /// The input is appended to the archive and the bounded state, and starts or continues a Run
    /// as appropriate. Any unblocked Conversation gets a queued `step` invocation.
    #[handler]
    async fn submit(
        &self,
        ctx: ObjectContext<'_>,
        input: Json<SubmitInput>,
    ) -> HandlerResult<Json<SubmitAck>> {
        let conversation = conversation_id(ctx.key())?;
        let mut state = load_state(&ctx).await?;
        let ack = handle_submit(
            &ctx,
            &self.deps,
            &conversation,
            &mut state,
            input.into_inner(),
        )
        .await?;
        ctx.set(STATE_KEY, Json(state));
        Ok(Json(ack))
    }

    /// Runs one Step: think once, then dispatch or perform the requested tool calls.
    ///
    /// Idempotent: does nothing when there is no active Run or while an open call, an Attention
    /// or a Wait is outstanding.
    #[handler(inactivity_timeout = "10m", abort_timeout = "1m", ingress_private)]
    async fn step(&self, ctx: ObjectContext<'_>) -> HandlerResult<()> {
        let conversation = conversation_id(ctx.key())?;
        let mut state = load_state(&ctx).await?;
        perform_step(&ctx, &self.deps, &conversation, &mut state).await?;
        ctx.set(STATE_KEY, Json(state));
        Ok(())
    }

    /// Stops the active Run, if any.
    ///
    /// Cancels dispatched `HandWorker` invocations, appends failed ToolResults for every call
    /// that will never receive one, clears pending Attention/Wait bookkeeping, appends a
    /// `SystemNote` and marks the Run `Stopped` in state.
    #[handler]
    async fn stop(&self, ctx: ObjectContext<'_>) -> HandlerResult<Json<StopAck>> {
        let conversation = conversation_id(ctx.key())?;
        let mut state = load_state(&ctx).await?;
        let stopped_run = stop_current_run(
            &ctx,
            &self.deps,
            &conversation,
            &mut state,
            "stop requested",
        )
        .await?;
        ctx.set(STATE_KEY, Json(state));
        Ok(Json(StopAck {
            stopped: stopped_run.is_some(),
            run_id: stopped_run.map(|run| run.as_str().to_owned()),
        }))
    }

    /// Describes the Conversation's state. Shared (read-only) so it can run concurrently with
    /// exclusive handlers.
    #[handler]
    async fn status(&self, ctx: SharedObjectContext<'_>) -> HandlerResult<Json<StatusReply>> {
        let state = ctx
            .get::<Json<ConversationState>>(STATE_KEY)
            .await?
            .map(Json::into_inner)
            .unwrap_or_default();
        Ok(Json(status_reply(&state, ctx.key())))
    }

    /// Returns a page of the transcript from the archive. Shared (read-only).
    ///
    /// Returns at most `limit` entries starting at `from_sequence`, in ascending sequence order;
    /// `last_sequence` is the sequence of the last returned entry, or `None` when the page is
    /// empty.
    #[handler]
    async fn entries(
        &self,
        ctx: SharedObjectContext<'_>,
        request: Json<PageRequest>,
    ) -> HandlerResult<Json<PageReply>> {
        let request = request.into_inner();
        let conversation = conversation_id(ctx.key())?;
        let entries = self
            .deps
            .archive()
            .entries_from(&conversation, request.from_sequence)
            .map_err(map_archive_error)?;
        let limit = request.limit as usize;
        let page: Vec<Entry> = entries.into_iter().take(limit).collect();
        let last_sequence = page.last().map(|entry| entry.meta().sequence());
        Ok(Json(PageReply {
            entries: page,
            last_sequence,
        }))
    }
}

/// Parses the object key into a [`ConversationId`].
fn conversation_id(key: &str) -> Result<ConversationId, HandlerError> {
    ConversationId::new(key.to_owned()).map_err(|error| terminal(error.to_string()))
}

/// Builds a terminal handler error.
fn terminal(message: impl Into<String>) -> HandlerError {
    TerminalError::new(message).into()
}

/// Maps an archive error: I/O errors are retryable, malformed or conflicting records are terminal.
fn map_archive_error(error: ArchiveError) -> HandlerError {
    if matches!(error, ArchiveError::Io { .. }) {
        HandlerError::from(error)
    } else {
        terminal(error.to_string())
    }
}

/// Maps a typed id error to a terminal handler error.
fn map_id_error(error: agent_core::IdError) -> HandlerError {
    terminal(error.to_string())
}

/// Loads the bounded state from an exclusive context, defaulting to a fresh state.
async fn load_state(ctx: &ObjectContext<'_>) -> Result<ConversationState, HandlerError> {
    Ok(ctx
        .get::<Json<ConversationState>>(STATE_KEY)
        .await?
        .map(Json::into_inner)
        .unwrap_or_default())
}

/// Returns the id of the active Run or a terminal error.
fn active_run_id(state: &ConversationState) -> Result<RunId, HandlerError> {
    state
        .current_run
        .as_ref()
        .map(|run| run.id.clone())
        .ok_or_else(|| terminal("no active run"))
}

/// Returns whether the active Run can advance to another Step.
fn can_advance(state: &ConversationState) -> bool {
    state.current_run.is_some()
        && state.open_calls.is_empty()
        && state.pending_attention.is_none()
        && state.pending_wait.is_none()
}

/// Queues a `step` invocation on this Conversation (fire-and-forget durable send).
fn send_step(ctx: &ObjectContext<'_>) {
    ctx.object_client::<ConversationClient>(ctx.key())
        .step()
        .send();
}

/// Resolves a target name for the `send`, `stop`, `status` and `wait` tools.
fn resolve_target(
    own: &ConversationId,
    state: &ConversationState,
    target: &str,
) -> Result<ConversationId, String> {
    resolve_target_id(own, state, target)
        .ok_or_else(|| format!("invalid target conversation `{target}`"))
}

/// Appends an Entry to the archive first and then to the bounded window.
fn commit_entry(
    deps: &Deps,
    conversation: &ConversationId,
    state: &mut ConversationState,
    entry: Entry,
) -> Result<Entry, HandlerError> {
    deps.archive()
        .append_entry(conversation, &entry)
        .map_err(map_archive_error)?;
    state.window.push(entry.clone());
    state.head = Some(entry.meta().id().clone());
    state.next_sequence = entry.meta().sequence().saturating_add(1);
    Ok(entry)
}

/// Builds an Entry for the next sequence of `state` under the active Run.
fn build_entry(
    state: &ConversationState,
    run_id: &RunId,
    kind: EntryKind,
    images: Vec<ImageRef>,
) -> Result<Entry, HandlerError> {
    let meta = crate::state::next_meta(state, run_id).map_err(map_id_error)?;
    if images.is_empty() {
        Ok(Entry::new(meta, kind))
    } else {
        Ok(Entry::new_with_images(meta, kind, images))
    }
}

/// Appends an Entry with no images under the active Run.
fn append_simple(
    deps: &Deps,
    conversation: &ConversationId,
    state: &mut ConversationState,
    kind: EntryKind,
) -> Result<Entry, HandlerError> {
    let run_id = active_run_id(state)?;
    let entry = build_entry(state, &run_id, kind, Vec::new())?;
    commit_entry(deps, conversation, state, entry)
}

/// Stores a tool output inline or externalizes it to the archive when it exceeds the policy.
fn store_tool_output(
    archive: &Archive,
    text: String,
    policy: ToolOutputPolicy,
) -> Result<ToolOutput, HandlerError> {
    if text.len() <= policy.large_output_threshold() {
        return Ok(ToolOutput::Inline { text });
    }
    let bytes = text.as_bytes();
    let reference = Archive::content_reference(bytes).map_err(map_archive_error)?;
    archive
        .store_blob(&reference, bytes)
        .map_err(map_archive_error)?;
    let (output, _full_text) = ToolOutput::from_text(text, reference, policy);
    Ok(output)
}

/// Applies `after_tool` hooks, stores large output, and appends a ToolResult Entry.
#[allow(clippy::too_many_arguments)]
fn append_tool_result(
    deps: &Deps,
    conversation: &ConversationId,
    state: &mut ConversationState,
    call_id: ToolCallId,
    tool_name: &str,
    output: String,
    failed: bool,
    images: Vec<ImageRef>,
) -> Result<Entry, HandlerError> {
    let hooks = deps.resolve_plugins().hooks();
    let output = apply_after_tool_hooks(&hooks, &call_id, tool_name, output, failed, &images);
    let tool_output =
        store_tool_output(deps.archive(), output, deps.config().tool_output_policy())?;
    let run_id = active_run_id(state)?;
    let meta = crate::state::next_meta(state, &run_id).map_err(map_id_error)?;
    let entry =
        Entry::tool_result_with_images(meta, call_id, tool_name, tool_output, images, failed);
    commit_entry(deps, conversation, state, entry)
}

/// Starts a new Run: appends its `Run` record to the archive and marks it active in state.
fn begin_run(
    deps: &Deps,
    conversation: &ConversationId,
    state: &mut ConversationState,
) -> Result<RunId, HandlerError> {
    let start_sequence = state.next_sequence;
    let run_id = RunId::new(format!("r{start_sequence}")).map_err(map_id_error)?;
    let first_entry_id = EntryId::new(format!("e{start_sequence}")).map_err(map_id_error)?;
    let run = Run::new(run_id.clone(), RunStatus::Active, Some(first_entry_id));
    deps.archive()
        .append_run(conversation, &run)
        .map_err(map_archive_error)?;
    state.current_run = Some(ActiveRun {
        id: run_id.clone(),
        steps: 0,
    });
    Ok(run_id)
}

/// Starts a new Run for queued Follow-up messages, when the Conversation is idle and has any.
fn start_followups(
    ctx: &ObjectContext<'_>,
    deps: &Deps,
    conversation: &ConversationId,
    state: &mut ConversationState,
) -> Result<bool, HandlerError> {
    if state.current_run.is_some() || state.follow_ups.is_empty() {
        return Ok(false);
    }
    let follow_ups = std::mem::take(&mut state.follow_ups);
    begin_run(deps, conversation, state)?;
    for text in follow_ups {
        append_simple(deps, conversation, state, EntryKind::UserMessage { text })?;
    }
    send_step(ctx);
    Ok(true)
}

/// Ends the active Run in state and notifies `run_end` hooks.
///
/// The archive Run record stays `Active` (the archive is append-only and rejects status updates);
/// the terminal status is recorded in [`ConversationState::last_run`].
fn end_run(deps: &Deps, state: &mut ConversationState, status: RunStatus, reason: &str) {
    let Some(run) = state.current_run.take() else {
        return;
    };
    state.last_run = Some(FinishedRun {
        run_id: run.id.clone(),
        status,
        reason: reason.to_owned(),
    });
    let hooks = deps.resolve_plugins().hooks();
    notify_run_end(&hooks, &run.id, status, reason);
}

/// Sends a Child report to the Parent Conversation after a Child Run completes with an answer.
fn send_child_report(
    ctx: &ObjectContext<'_>,
    parent: &ConversationId,
    child: &ConversationId,
    report: &str,
) {
    ctx.object_client::<ConversationClient>(parent.as_str())
        .submit(Json(SubmitInput::ChildReport {
            child_id: child.clone(),
            report: report.to_owned(),
        }))
        .send();
}

/// Dispatches one Hand tool call to the `HandWorker` service and records it as open.
///
/// Returns `Err(message)` when the request could not be dispatched; the caller records a failed
/// ToolResult in that case.
async fn dispatch_hand_call(
    ctx: &ObjectContext<'_>,
    deps: &Deps,
    state: &mut ConversationState,
    conversation_key: &str,
    call_id: &ToolCallId,
    tool_name: &str,
    arguments: String,
) -> Result<(), String> {
    let root = deps.config().root_path(state.root.as_deref());
    let request = ToolRunRequest {
        conversation: conversation_key.to_owned(),
        call_id: call_id.clone(),
        tool_name: tool_name.to_owned(),
        arguments,
        root: Some(path_to_string(&root)),
    };
    match ctx
        .service_client::<HandWorkerClient>()
        .run_tool(Json(request))
        .send()
        .await
    {
        Ok(handle) => {
            state.open_calls.push(OpenCall {
                call_id: call_id.clone(),
                tool_name: tool_name.to_owned(),
                invocation_id: handle.invocation_id().to_owned(),
            });
            Ok(())
        }
        Err(error) => Err(format!("could not dispatch tool `{tool_name}`: {error}")),
    }
}

/// Raises an Attention: appends the Attention Entry, records it as pending, registers it in the
/// global `Asks` object, and schedules its timeout timer when the runtime has one configured.
///
/// If the timeout timer cannot be scheduled, a failed ToolResult is appended for the call and no
/// Attention is raised.
#[allow(clippy::too_many_arguments)]
async fn raise_attention(
    ctx: &ObjectContext<'_>,
    deps: &Deps,
    conversation: &ConversationId,
    state: &mut ConversationState,
    call_id: ToolCallId,
    tool_name: &str,
    question: String,
    kind: AttentionKind,
    approval: bool,
    arguments: String,
) -> Result<(), HandlerError> {
    let attention_id =
        AttentionId::new(format!("attn-{}", state.next_sequence)).map_err(map_id_error)?;
    let timeout = deps.config().ask_timeout;
    let timer_name = timeout.map(|_| format!("attention-timer-{attention_id}"));
    if let (Some(delay), Some(name)) = (timeout, timer_name.clone()) {
        let scheduled = ctx
            .object_client::<ConversationClient>(ctx.key())
            .submit(Json(SubmitInput::Timer { name }))
            .send_after(delay)
            .await;
        if let Err(error) = scheduled {
            append_tool_result(
                deps,
                conversation,
                state,
                call_id,
                tool_name,
                format!("could not schedule attention timeout: {error}"),
                true,
                Vec::new(),
            )?;
            return Ok(());
        }
    }
    append_simple(
        deps,
        conversation,
        state,
        EntryKind::Attention {
            id: attention_id.clone(),
            prompt: question.clone(),
            kind,
        },
    )?;
    state.pending_attention = Some(PendingAttention {
        attention_id: attention_id.clone(),
        call_id,
        tool_name: tool_name.to_owned(),
        question: question.clone(),
        kind,
        approval,
        arguments,
        timer_name,
    });
    ctx.object_client::<AsksClient>(ASKS_KEY)
        .raise(Json(AskRecord {
            conversation: conversation.as_str().to_owned(),
            attention_id,
            prompt: question,
            kind,
        }))
        .send();
    Ok(())
}

/// Removes an Attention from the global `Asks` object.
fn resolve_ask(ctx: &ObjectContext<'_>, conversation: &ConversationId, attention_id: &AttentionId) {
    ctx.object_client::<AsksClient>(ASKS_KEY)
        .resolve(Json(AskResolution {
            conversation: conversation.as_str().to_owned(),
            attention_id: attention_id.clone(),
        }))
        .send();
}

/// Handles `submit` for all Input variants.
async fn handle_submit(
    ctx: &ObjectContext<'_>,
    deps: &Deps,
    conversation: &ConversationId,
    state: &mut ConversationState,
    input: SubmitInput,
) -> Result<SubmitAck, HandlerError> {
    match input {
        SubmitInput::Message { text, steer } => {
            handle_message(ctx, deps, conversation, state, text, steer).await
        }
        SubmitInput::ToolResult {
            call_id,
            tool_name: _,
            output,
            failed,
            images,
        } => {
            handle_tool_result(
                ctx,
                deps,
                conversation,
                state,
                call_id,
                output,
                failed,
                images,
            )
            .await
        }
        SubmitInput::ChildReport { child_id, report } => {
            handle_child_report(ctx, deps, conversation, state, child_id, report).await
        }
        SubmitInput::Answer {
            attention_id,
            value,
        } => handle_answer(ctx, deps, conversation, state, attention_id, value).await,
        SubmitInput::Timer { name } => handle_timer(ctx, deps, conversation, state, &name).await,
    }
}

/// Handles a `Message` Input: Steer, Follow-up, or the start of a new Run.
async fn handle_message(
    ctx: &ObjectContext<'_>,
    deps: &Deps,
    conversation: &ConversationId,
    state: &mut ConversationState,
    text: String,
    steer: bool,
) -> Result<SubmitAck, HandlerError> {
    match route_message(state, steer) {
        MessageRoute::Steer => {
            let run_id = active_run_id(state)?;
            append_simple(deps, conversation, state, EntryKind::UserMessage { text })?;
            if can_advance(state) {
                send_step(ctx);
            }
            Ok(SubmitAck {
                accepted: true,
                started: false,
                run_id: Some(run_id.as_str().to_owned()),
            })
        }
        MessageRoute::FollowUp => {
            let run_id = active_run_id(state)?;
            state.follow_ups.push(text);
            Ok(SubmitAck {
                accepted: true,
                started: false,
                run_id: Some(run_id.as_str().to_owned()),
            })
        }
        MessageRoute::NewRun => {
            let run_id = begin_run(deps, conversation, state)?;
            append_simple(deps, conversation, state, EntryKind::UserMessage { text })?;
            send_step(ctx);
            Ok(SubmitAck {
                accepted: true,
                started: true,
                run_id: Some(run_id.as_str().to_owned()),
            })
        }
    }
}

/// Handles a `ToolResult` Input from a `HandWorker`.
#[allow(clippy::too_many_arguments)]
async fn handle_tool_result(
    ctx: &ObjectContext<'_>,
    deps: &Deps,
    conversation: &ConversationId,
    state: &mut ConversationState,
    call_id: ToolCallId,
    output: String,
    failed: bool,
    images: Vec<ImageRef>,
) -> Result<SubmitAck, HandlerError> {
    for image in &images {
        if image.validate().is_err() {
            return Ok(SubmitAck::rejected());
        }
    }
    let Some(run_id) = state.current_run.as_ref().map(|run| run.id.clone()) else {
        return Ok(SubmitAck::rejected());
    };
    let Some(position) = state
        .open_calls
        .iter()
        .position(|open| open.call_id == call_id)
    else {
        return Ok(SubmitAck::rejected());
    };
    let open = state.open_calls.remove(position);
    append_tool_result(
        deps,
        conversation,
        state,
        call_id,
        &open.tool_name,
        output,
        failed,
        images,
    )?;
    if can_advance(state) {
        send_step(ctx);
    }
    Ok(SubmitAck {
        accepted: true,
        started: false,
        run_id: Some(run_id.as_str().to_owned()),
    })
}

/// Handles a `ChildReport` Input: appends it, resolves a pending Wait when satisfied, and starts
/// a Run when idle.
async fn handle_child_report(
    ctx: &ObjectContext<'_>,
    deps: &Deps,
    conversation: &ConversationId,
    state: &mut ConversationState,
    child_id: ConversationId,
    report: String,
) -> Result<SubmitAck, HandlerError> {
    let started = state.is_idle();
    let run_id = if started {
        begin_run(deps, conversation, state)?
    } else {
        active_run_id(state)?
    };
    append_simple(
        deps,
        conversation,
        state,
        EntryKind::ChildReported { child_id, report },
    )?;
    if let Some(wait) = state.pending_wait.clone()
        && all_targets_reported(&state.window, &wait.targets)
    {
        state.pending_wait = None;
        let labels = wait
            .targets
            .iter()
            .map(|target| target_label(target, conversation.as_str()))
            .collect::<Vec<_>>()
            .join(", ");
        append_tool_result(
            deps,
            conversation,
            state,
            wait.call_id,
            &wait.tool_name,
            format!("reported: {labels}"),
            false,
            Vec::new(),
        )?;
    }
    if can_advance(state) {
        send_step(ctx);
    }
    Ok(SubmitAck {
        accepted: true,
        started,
        run_id: Some(run_id.as_str().to_owned()),
    })
}

/// Handles an `Answer` Input to the pending Attention.
async fn handle_answer(
    ctx: &ObjectContext<'_>,
    deps: &Deps,
    conversation: &ConversationId,
    state: &mut ConversationState,
    attention_id: AttentionId,
    value: AnswerValue,
) -> Result<SubmitAck, HandlerError> {
    let Some(pending) = state.pending_attention.clone() else {
        return Ok(SubmitAck::rejected());
    };
    if pending.attention_id != attention_id {
        return Ok(SubmitAck::rejected());
    }
    match finish_attention(ctx, deps, conversation, state, pending, value, false).await? {
        Some(run_id) => Ok(SubmitAck {
            accepted: true,
            started: false,
            run_id: Some(run_id.as_str().to_owned()),
        }),
        None => Ok(SubmitAck::rejected()),
    }
}

/// Returns the Answer value recorded when an Attention times out with `answer`.
fn timeout_answer_value(answer: TimeoutAnswer) -> AnswerValue {
    match answer {
        TimeoutAnswer::Reject => AnswerValue::Rejected,
        TimeoutAnswer::Deny => AnswerValue::Text("denied".to_owned()),
    }
}

/// Resolves a pending Attention with `value`: records the Answer, removes the Attention from
/// `Asks`, and continues the waiting tool call. Returns the active Run id, or `None` when there
/// is no active Run (nothing is changed then).
///
/// `timed_out` marks an Answer synthesized by the runtime's timeout instead of a human answer;
/// the ToolResult then says the Attention timed out instead of attributing the answer to a human.
async fn finish_attention(
    ctx: &ObjectContext<'_>,
    deps: &Deps,
    conversation: &ConversationId,
    state: &mut ConversationState,
    pending: PendingAttention,
    value: AnswerValue,
    timed_out: bool,
) -> Result<Option<RunId>, HandlerError> {
    let Some(run_id) = state.current_run.as_ref().map(|run| run.id.clone()) else {
        return Ok(None);
    };
    let attention_id = pending.attention_id.clone();
    state.pending_attention = None;
    append_simple(
        deps,
        conversation,
        state,
        EntryKind::Answer {
            attention_id: attention_id.clone(),
            answer: value.clone(),
        },
    )?;
    resolve_ask(ctx, conversation, &attention_id);

    if pending.approval {
        match value {
            AnswerValue::Approved => {
                if let Err(message) = dispatch_hand_call(
                    ctx,
                    deps,
                    state,
                    conversation.as_str(),
                    &pending.call_id,
                    &pending.tool_name,
                    pending.arguments.clone(),
                )
                .await
                {
                    append_tool_result(
                        deps,
                        conversation,
                        state,
                        pending.call_id.clone(),
                        &pending.tool_name,
                        message,
                        true,
                        Vec::new(),
                    )?;
                }
            }
            AnswerValue::Rejected => {
                let text = if timed_out {
                    "approval timed out; rejected".to_owned()
                } else {
                    "rejected by a human".to_owned()
                };
                append_tool_result(
                    deps,
                    conversation,
                    state,
                    pending.call_id.clone(),
                    &pending.tool_name,
                    text,
                    true,
                    Vec::new(),
                )?;
            }
            AnswerValue::Text(text) => {
                let text = if timed_out {
                    format!("approval timed out; {text}")
                } else {
                    format!("rejected by a human: {text}")
                };
                append_tool_result(
                    deps,
                    conversation,
                    state,
                    pending.call_id.clone(),
                    &pending.tool_name,
                    text,
                    true,
                    Vec::new(),
                )?;
            }
        }
    } else {
        let text = if timed_out {
            format!("timed out waiting for an answer: {}", answer_text(&value))
        } else {
            answer_text(&value)
        };
        append_tool_result(
            deps,
            conversation,
            state,
            pending.call_id.clone(),
            &pending.tool_name,
            text,
            false,
            Vec::new(),
        )?;
    }
    if can_advance(state) {
        send_step(ctx);
    }
    Ok(Some(run_id))
}

/// Handles a `Timer` Input: resolves a timed-out Attention or the pending Wait whose timer
/// matched.
async fn handle_timer(
    ctx: &ObjectContext<'_>,
    deps: &Deps,
    conversation: &ConversationId,
    state: &mut ConversationState,
    name: &str,
) -> Result<SubmitAck, HandlerError> {
    if let Some(pending) = state.pending_attention.clone()
        && pending.timer_name.as_deref() == Some(name)
    {
        let config = deps.config();
        let choice = if pending.approval {
            config
                .agent_profile(conversation.as_str())
                .hand_timeout_answer
        } else {
            config.ask_on_timeout
        };
        let value = timeout_answer_value(choice);
        if let Some(run_id) =
            finish_attention(ctx, deps, conversation, state, pending, value, true).await?
        {
            return Ok(SubmitAck {
                accepted: true,
                started: false,
                run_id: Some(run_id.as_str().to_owned()),
            });
        }
        return Ok(SubmitAck::rejected());
    }
    let Some(wait) = state.pending_wait.clone() else {
        return Ok(SubmitAck::rejected());
    };
    if wait.timer_name.as_deref() != Some(name) {
        return Ok(SubmitAck::rejected());
    }
    let Some(run_id) = state.current_run.as_ref().map(|run| run.id.clone()) else {
        return Ok(SubmitAck::rejected());
    };
    state.pending_wait = None;
    let missing = wait
        .targets
        .iter()
        .filter(|target| !crate::state::is_child_reported(&state.window, target))
        .map(|target| target_label(target, conversation.as_str()))
        .collect::<Vec<_>>()
        .join(", ");
    append_tool_result(
        deps,
        conversation,
        state,
        wait.call_id,
        &wait.tool_name,
        format!("timed out waiting for: {missing}"),
        false,
        Vec::new(),
    )?;
    if can_advance(state) {
        send_step(ctx);
    }
    Ok(SubmitAck {
        accepted: true,
        started: false,
        run_id: Some(run_id.as_str().to_owned()),
    })
}

/// Stops the active Run: cancels Hand invocations, closes dangling calls, clears bookkeeping,
/// appends a `SystemNote`, ends the Run as `Stopped` and starts any queued Follow-up Run.
async fn stop_current_run(
    ctx: &ObjectContext<'_>,
    deps: &Deps,
    conversation: &ConversationId,
    state: &mut ConversationState,
    reason: &str,
) -> Result<Option<RunId>, HandlerError> {
    let Some(run) = state.current_run.clone() else {
        return Ok(None);
    };
    for open in &state.open_calls {
        if !open.invocation_id.is_empty() {
            ctx.invocation_handle(open.invocation_id.clone()).cancel();
        }
    }
    let unresolved = unresolved_tool_calls(&state.window);
    for (call_id, tool_name) in unresolved {
        append_tool_result(
            deps,
            conversation,
            state,
            call_id,
            &tool_name,
            "stopped".to_owned(),
            true,
            Vec::new(),
        )?;
    }
    state.open_calls.clear();
    if let Some(attention) = state.pending_attention.take() {
        resolve_ask(ctx, conversation, &attention.attention_id);
    }
    state.pending_wait = None;
    let note = if reason.is_empty() {
        "Run stopped".to_owned()
    } else {
        format!("Run stopped: {reason}")
    };
    append_simple(
        deps,
        conversation,
        state,
        EntryKind::SystemNote { text: note },
    )?;
    end_run(deps, state, RunStatus::Stopped, reason);
    start_followups(ctx, deps, conversation, state)?;
    Ok(Some(run.id))
}

/// Converts a `ModelReply` into the serde record journaled by `ctx.run`.
fn record_from_reply(reply: ModelReply) -> ModelReplyRecord {
    let stop = match reply.stop() {
        StopReason::EndTurn => "end_turn".to_owned(),
        StopReason::ToolUse => "tool_use".to_owned(),
        StopReason::MaxTokens => "max_tokens".to_owned(),
        StopReason::Other(reason) => format!("other: {reason}"),
    };
    let usage = reply.usage();
    ModelReplyRecord {
        text: reply.text_content().to_owned(),
        reasoning: reply.reasoning().map(str::to_owned),
        tool_calls: reply.requested_tool_calls().to_vec(),
        usage: ModelUsageRecord {
            input_tokens: usage.input_tokens(),
            output_tokens: usage.output_tokens(),
            cached_input_tokens: usage.cached_input_tokens(),
        },
        stop,
    }
}

/// Maps a model error: configuration and API-key errors are terminal, provider errors retryable.
fn map_model_error(error: ModelError) -> HandlerError {
    match error {
        ModelError::MissingApiKey { .. }
        | ModelError::EmptyApiKey { .. }
        | ModelError::InvalidApiKey { .. }
        | ModelError::InvalidConfig { .. } => terminal(error.to_string()),
        other => HandlerError::from(other),
    }
}

/// Runs one model call inside a journaled `ctx.run` with the configured retry budget.
async fn run_model(
    ctx: &ObjectContext<'_>,
    model: Arc<dyn Model>,
    request: ModelRequest,
    operation: &str,
    max_attempts: u32,
) -> Result<ModelReplyRecord, TerminalError> {
    let result = ctx
        .run(move || {
            let model = Arc::clone(&model);
            let request = request.clone();
            async move {
                model
                    .complete(request, ProgressSink::noop())
                    .await
                    .map(|reply| Json(record_from_reply(reply)))
                    .map_err(map_model_error)
            }
        })
        .name(operation.to_owned())
        .retry_policy(RunRetryPolicy::new().max_attempts(max_attempts.max(1)))
        .await?;
    Ok(result.into_inner())
}

/// Extracts the summary text from a journaled model reply, discarding the unused metadata.
fn reply_text(record: ModelReplyRecord) -> String {
    let ModelReplyRecord {
        text,
        reasoning,
        tool_calls,
        usage,
        stop,
    } = record;
    let _ = (reasoning, tool_calls, usage, stop);
    text
}

/// Records a failed Run with a SystemNote and starts queued Follow-ups.
fn fail_run_with_note(
    ctx: &ObjectContext<'_>,
    deps: &Deps,
    conversation: &ConversationId,
    state: &mut ConversationState,
    note: String,
    reason: &str,
) -> Result<(), HandlerError> {
    append_simple(
        deps,
        conversation,
        state,
        EntryKind::SystemNote { text: note },
    )?;
    end_run(deps, state, RunStatus::Failed, reason);
    start_followups(ctx, deps, conversation, state)?;
    Ok(())
}

/// Runs one Step.
async fn perform_step(
    ctx: &ObjectContext<'_>,
    deps: &Deps,
    conversation: &ConversationId,
    state: &mut ConversationState,
) -> Result<(), HandlerError> {
    let config = deps.config();
    let profile = config.agent_profile(conversation.as_str());
    let Some(run) = state.current_run.clone() else {
        return Ok(());
    };
    if !state.open_calls.is_empty()
        || state.pending_attention.is_some()
        || state.pending_wait.is_some()
    {
        return Ok(());
    }
    if run.steps >= profile.max_steps {
        append_simple(
            deps,
            conversation,
            state,
            EntryKind::SystemNote {
                text: "step limit reached".to_owned(),
            },
        )?;
        end_run(deps, state, RunStatus::Stopped, "step limit reached");
        start_followups(ctx, deps, conversation, state)?;
        return Ok(());
    }

    // Build the model request from the bounded window.
    let hooks = deps.resolve_plugins().hooks();
    let root = profile.root_path(state.root.as_deref());
    let sections = deps.resolve_plugins().prompt_sections();
    let system = crate::prompt::system_prompt(config, &profile, &root, &sections);
    let tool_definitions = deps.tool_definitions();
    let transcript = match materialize_window(&state.window, Some(&run.id)) {
        Ok(transcript) => transcript,
        Err(error) => {
            return fail_run_with_note(
                ctx,
                deps,
                conversation,
                state,
                format!("failed to build context: {error}"),
                "context error",
            );
        }
    };
    let Some(leaf) = transcript
        .entries()
        .last()
        .map(|entry| entry.meta().id().clone())
    else {
        return fail_run_with_note(
            ctx,
            deps,
            conversation,
            state,
            "no input to process".to_owned(),
            "empty context",
        );
    };
    let context =
        match build_model_context_with_policy(&transcript, &leaf, config.tool_output_policy()) {
            Ok(context) => context,
            Err(error) => {
                return fail_run_with_note(
                    ctx,
                    deps,
                    conversation,
                    state,
                    format!("failed to build context: {error}"),
                    "context error",
                );
            }
        };
    notify_before_request(&hooks, context.entries());
    let resolver = ArchiveImageResolver::new(deps.archive());
    let request = match build_request_with_images(
        &context,
        &system,
        &tool_definitions,
        profile.model_limits(config.model_limits),
        &resolver,
    ) {
        Ok(request) => request,
        Err(error) => {
            return fail_run_with_note(
                ctx,
                deps,
                conversation,
                state,
                format!("failed to build model request: {error}"),
                "request error",
            );
        }
    };

    // Think once.
    let model_name = profile.model.clone();
    let model = match deps.models().model(&model_name) {
        Ok(model) => model,
        Err(message) => {
            return fail_run_with_note(
                ctx,
                deps,
                conversation,
                state,
                format!("model `{model_name}` is not available: {message}"),
                "model unavailable",
            );
        }
    };
    let reply = match run_model(ctx, model, request, "model", config.transient_retries).await {
        Ok(reply) => reply,
        Err(error) => {
            return fail_run_with_note(
                ctx,
                deps,
                conversation,
                state,
                format!("model call failed: {error}"),
                "model failure",
            );
        }
    };
    let ModelReplyRecord {
        text,
        reasoning,
        tool_calls,
        usage,
        stop,
    } = reply;
    let _ = (usage, stop);

    append_simple(
        deps,
        conversation,
        state,
        EntryKind::AssistantMessage {
            text: text.clone(),
            reasoning,
            tool_calls: tool_calls.clone(),
        },
    )?;
    if let Some(active) = state.current_run.as_mut() {
        active.steps = active.steps.saturating_add(1);
    }

    // No tool calls: the Run is complete with this answer.
    if tool_calls.is_empty() {
        end_run(deps, state, RunStatus::Completed, "answered");
        if let Some(parent) = parent_of(conversation) {
            send_child_report(ctx, &parent, conversation, &text);
        }
        start_followups(ctx, deps, conversation, state)?;
        return Ok(());
    }

    // Process the tool calls in order.
    let tool_calls_count = tool_calls.len();
    let mut hand_calls = 0usize;
    for call in &tool_calls {
        if state.current_run.is_none() {
            break;
        }
        if let Some(brain_tool) = deps.brain_tool(call.name()) {
            let request =
                ToolCallRequest::new(call.call_id().clone(), call.name(), call.arguments());
            match brain_tool.execute_brain(request).await {
                Ok(BrainReply { response, effect }) => {
                    let flow = perform_brain_effect(
                        ctx,
                        deps,
                        conversation,
                        state,
                        call,
                        effect,
                        response,
                        tool_calls_count,
                    )
                    .await?;
                    if flow == EffectFlow::StopStep {
                        return Ok(());
                    }
                }
                Err(error) => {
                    append_tool_result(
                        deps,
                        conversation,
                        state,
                        call.call_id().clone(),
                        call.name(),
                        error.to_string(),
                        true,
                        Vec::new(),
                    )?;
                }
            }
        } else if deps.hand_tool(call.name()).is_some() {
            hand_calls = hand_calls.saturating_add(1);
            if hand_calls > config.max_hand_calls_per_step {
                append_tool_result(
                    deps,
                    conversation,
                    state,
                    call.call_id().clone(),
                    call.name(),
                    format!(
                        "per-step limit of {} hand tool calls exceeded",
                        config.max_hand_calls_per_step
                    ),
                    true,
                    Vec::new(),
                )?;
                continue;
            }
            let decision = evaluate_permission(
                config,
                call.call_id(),
                call.name(),
                call.arguments(),
                &hooks,
            );
            match decision.verdict {
                Verdict::Auto => {
                    if let Err(message) = dispatch_hand_call(
                        ctx,
                        deps,
                        state,
                        conversation.as_str(),
                        call.call_id(),
                        call.name(),
                        decision.arguments,
                    )
                    .await
                    {
                        append_tool_result(
                            deps,
                            conversation,
                            state,
                            call.call_id().clone(),
                            call.name(),
                            message,
                            true,
                            Vec::new(),
                        )?;
                    }
                }
                Verdict::Deny | Verdict::Unknown => {
                    let reason = decision
                        .deny_reason
                        .unwrap_or_else(|| "denied by permission rule".to_owned());
                    append_tool_result(
                        deps,
                        conversation,
                        state,
                        call.call_id().clone(),
                        call.name(),
                        reason,
                        true,
                        Vec::new(),
                    )?;
                }
                Verdict::Ask => {
                    if state.pending_attention.is_some() {
                        append_tool_result(
                            deps,
                            conversation,
                            state,
                            call.call_id().clone(),
                            call.name(),
                            "another approval is already pending".to_owned(),
                            true,
                            Vec::new(),
                        )?;
                    } else {
                        let question = decision.ask_question.unwrap_or_else(|| {
                            format!(
                                "Allow `{}` with arguments `{}`?",
                                call.name(),
                                decision.arguments
                            )
                        });
                        raise_attention(
                            ctx,
                            deps,
                            conversation,
                            state,
                            call.call_id().clone(),
                            call.name(),
                            question,
                            AttentionKind::Approval,
                            true,
                            decision.arguments,
                        )
                        .await?;
                    }
                }
            }
        } else {
            append_tool_result(
                deps,
                conversation,
                state,
                call.call_id().clone(),
                call.name(),
                format!("unknown tool `{}`", call.name()),
                true,
                Vec::new(),
            )?;
        }
    }

    if can_advance(state) {
        send_step(ctx);
    }
    Ok(())
}

/// Performs one Brain effect and appends its ToolResult (except for effects whose ToolResult is
/// deferred until an Answer or Child report arrives).
#[allow(clippy::too_many_arguments)]
async fn perform_brain_effect(
    ctx: &ObjectContext<'_>,
    deps: &Deps,
    conversation: &ConversationId,
    state: &mut ConversationState,
    call: &ToolCall,
    effect: BrainEffect,
    response: ToolCallResponse,
    tool_calls_count: usize,
) -> Result<EffectFlow, HandlerError> {
    match effect {
        BrainEffect::SpawnChild {
            name,
            message,
            root,
        } => {
            let max_children = deps
                .config()
                .agent_profile(conversation.as_str())
                .max_children;
            let first_time = !state.children.iter().any(|existing| existing == &name);
            if first_time && state.children.len() >= max_children {
                append_tool_result(
                    deps,
                    conversation,
                    state,
                    call.call_id().clone(),
                    call.name(),
                    format!(
                        "cannot spawn child `{name}`: limit of {max_children} children reached"
                    ),
                    true,
                    Vec::new(),
                )?;
                return Ok(EffectFlow::Continue);
            }
            let child_id = ConversationId::new(format!("{}/{}", conversation.as_str(), name))
                .map_err(map_id_error)?;
            if first_time {
                state.children.push(name.clone());
                ctx.object_client::<ConversationClient>(child_id.as_str())
                    .init(Json(InitRequest { root }))
                    .send();
            }
            ctx.object_client::<ConversationClient>(child_id.as_str())
                .submit(Json(SubmitInput::Message {
                    text: message.clone(),
                    steer: false,
                }))
                .send();
            append_tool_result(
                deps,
                conversation,
                state,
                call.call_id().clone(),
                call.name(),
                format!("started child {name}"),
                false,
                Vec::new(),
            )?;
            if first_time {
                append_simple(
                    deps,
                    conversation,
                    state,
                    EntryKind::ChildSpawned {
                        child_id,
                        request: message,
                    },
                )?;
            }
            Ok(EffectFlow::Continue)
        }
        BrainEffect::Send { to, message, steer } => {
            let target_id = match resolve_target(conversation, state, &to) {
                Ok(id) => id,
                Err(error) => {
                    append_tool_result(
                        deps,
                        conversation,
                        state,
                        call.call_id().clone(),
                        call.name(),
                        error,
                        true,
                        Vec::new(),
                    )?;
                    return Ok(EffectFlow::Continue);
                }
            };
            ctx.object_client::<ConversationClient>(target_id.as_str())
                .submit(Json(SubmitInput::Message {
                    text: message,
                    steer,
                }))
                .send();
            append_tool_result(
                deps,
                conversation,
                state,
                call.call_id().clone(),
                call.name(),
                "sent".to_owned(),
                false,
                Vec::new(),
            )?;
            Ok(EffectFlow::Continue)
        }
        BrainEffect::Stop { target } => match target {
            None => {
                append_tool_result(
                    deps,
                    conversation,
                    state,
                    call.call_id().clone(),
                    call.name(),
                    response.output,
                    false,
                    Vec::new(),
                )?;
                stop_current_run(ctx, deps, conversation, state, "stopped by the agent").await?;
                Ok(EffectFlow::StopStep)
            }
            Some(target) => {
                let target_id = match resolve_target(conversation, state, &target) {
                    Ok(id) => id,
                    Err(error) => {
                        append_tool_result(
                            deps,
                            conversation,
                            state,
                            call.call_id().clone(),
                            call.name(),
                            error,
                            true,
                            Vec::new(),
                        )?;
                        return Ok(EffectFlow::Continue);
                    }
                };
                ctx.object_client::<ConversationClient>(target_id.as_str())
                    .stop()
                    .send();
                append_tool_result(
                    deps,
                    conversation,
                    state,
                    call.call_id().clone(),
                    call.name(),
                    format!("stop requested for {target_id}"),
                    false,
                    Vec::new(),
                )?;
                Ok(EffectFlow::Continue)
            }
        },
        BrainEffect::Status { target } => {
            let output = match target {
                None => status_reply(state, conversation.as_str()).text,
                Some(target) => {
                    let target_id = match resolve_target(conversation, state, &target) {
                        Ok(id) => id,
                        Err(error) => {
                            append_tool_result(
                                deps,
                                conversation,
                                state,
                                call.call_id().clone(),
                                call.name(),
                                error,
                                true,
                                Vec::new(),
                            )?;
                            return Ok(EffectFlow::Continue);
                        }
                    };
                    if target_id == *conversation {
                        status_reply(state, conversation.as_str()).text
                    } else {
                        match ctx
                            .object_client::<ConversationClient>(target_id.as_str())
                            .status()
                            .call()
                            .await
                        {
                            Ok(Json(status)) => status.text,
                            Err(error) => {
                                append_tool_result(
                                    deps,
                                    conversation,
                                    state,
                                    call.call_id().clone(),
                                    call.name(),
                                    format!("could not read status of {target_id}: {error}"),
                                    true,
                                    Vec::new(),
                                )?;
                                return Ok(EffectFlow::Continue);
                            }
                        }
                    }
                }
            };
            append_tool_result(
                deps,
                conversation,
                state,
                call.call_id().clone(),
                call.name(),
                output,
                false,
                Vec::new(),
            )?;
            Ok(EffectFlow::Continue)
        }
        BrainEffect::Wait {
            targets,
            timeout_seconds,
        } => {
            if state.pending_wait.is_some() {
                append_tool_result(
                    deps,
                    conversation,
                    state,
                    call.call_id().clone(),
                    call.name(),
                    "another wait is already pending".to_owned(),
                    true,
                    Vec::new(),
                )?;
                return Ok(EffectFlow::Continue);
            }
            let Some(resolved) = resolve_target_ids(conversation, state, &targets) else {
                append_tool_result(
                    deps,
                    conversation,
                    state,
                    call.call_id().clone(),
                    call.name(),
                    "invalid wait target".to_owned(),
                    true,
                    Vec::new(),
                )?;
                return Ok(EffectFlow::Continue);
            };
            let labels = resolved
                .iter()
                .map(|target| target_label(target, conversation.as_str()))
                .collect::<Vec<_>>()
                .join(", ");
            if all_targets_reported(&state.window, &resolved) {
                append_tool_result(
                    deps,
                    conversation,
                    state,
                    call.call_id().clone(),
                    call.name(),
                    format!("already reported: {labels}"),
                    false,
                    Vec::new(),
                )?;
                return Ok(EffectFlow::Continue);
            }
            let timer_name = timeout_seconds.map(|_| format!("wait-timer-{}", state.next_sequence));
            if let (Some(seconds), Some(name)) = (timeout_seconds, timer_name.clone()) {
                let scheduled = ctx
                    .object_client::<ConversationClient>(ctx.key())
                    .submit(Json(SubmitInput::Timer { name }))
                    .send_after(Duration::from_secs(seconds))
                    .await;
                if let Err(error) = scheduled {
                    append_tool_result(
                        deps,
                        conversation,
                        state,
                        call.call_id().clone(),
                        call.name(),
                        format!("could not schedule wait timer: {error}"),
                        true,
                        Vec::new(),
                    )?;
                    return Ok(EffectFlow::Continue);
                }
            }
            state.pending_wait = Some(PendingWait {
                call_id: call.call_id().clone(),
                tool_name: call.name().to_owned(),
                targets: resolved,
                timer_name,
                timeout_seconds,
            });
            Ok(EffectFlow::Continue)
        }
        BrainEffect::Ask { question, kind } => {
            if state.pending_attention.is_some() {
                append_tool_result(
                    deps,
                    conversation,
                    state,
                    call.call_id().clone(),
                    call.name(),
                    "another approval is already pending".to_owned(),
                    true,
                    Vec::new(),
                )?;
                return Ok(EffectFlow::Continue);
            }
            let attention_kind = match kind {
                AskKind::Question => AttentionKind::Question,
                AskKind::Approval => AttentionKind::Approval,
            };
            raise_attention(
                ctx,
                deps,
                conversation,
                state,
                call.call_id().clone(),
                call.name(),
                question,
                attention_kind,
                false,
                String::new(),
            )
            .await?;
            Ok(EffectFlow::Continue)
        }
        BrainEffect::Compact { keep, handoff } => {
            perform_compact(
                ctx,
                deps,
                conversation,
                state,
                call,
                &keep,
                handoff,
                tool_calls_count,
            )
            .await
        }
    }
}

/// Plans Compaction over the current window with a synthetic compact ToolResult appended.
#[allow(clippy::too_many_arguments)]
fn plan_compact_window(
    window: &[Entry],
    run_id: &RunId,
    synthetic_id: &EntryId,
    call_id: &ToolCallId,
    tool_name: &str,
    result_text: String,
    keep: &str,
    policy: ToolOutputPolicy,
) -> Result<agent_core::CompactionPlan, ()> {
    let parent = window.last().map(|entry| entry.meta().id().clone());
    let meta = EntryMeta::new(synthetic_id.clone(), parent, run_id.clone(), 0);
    let synthetic = Entry::new(
        meta,
        EntryKind::tool_result(
            call_id.clone(),
            tool_name,
            ToolOutput::Inline { text: result_text },
            false,
        ),
    );
    let mut window_with_result = window.to_vec();
    window_with_result.push(synthetic);
    let transcript =
        materialize_window(&window_with_result, Some(run_id)).map_err(|_: WindowError| ())?;
    let keep = KeepSpec::new(std::iter::empty::<EntryId>(), keep.to_owned());
    plan_compaction_with_policy(&transcript, synthetic_id, &keep, policy).map_err(|_| ())
}

/// Records a failed Compaction, fails the Run and ends the Step.
fn fail_compact(
    ctx: &ObjectContext<'_>,
    deps: &Deps,
    conversation: &ConversationId,
    state: &mut ConversationState,
    call: &ToolCall,
    message: String,
) -> Result<EffectFlow, HandlerError> {
    append_tool_result(
        deps,
        conversation,
        state,
        call.call_id().clone(),
        call.name(),
        format!("compaction failed: {message}"),
        true,
        Vec::new(),
    )?;
    append_simple(
        deps,
        conversation,
        state,
        EntryKind::SystemNote {
            text: format!("compaction failed: {message}"),
        },
    )?;
    end_run(deps, state, RunStatus::Failed, "compaction failed");
    start_followups(ctx, deps, conversation, state)?;
    Ok(EffectFlow::StopStep)
}

/// Performs the `compact` Brain effect.
#[allow(clippy::too_many_arguments)]
async fn perform_compact(
    ctx: &ObjectContext<'_>,
    deps: &Deps,
    conversation: &ConversationId,
    state: &mut ConversationState,
    call: &ToolCall,
    keep: &str,
    handoff: bool,
    tool_calls_count: usize,
) -> Result<EffectFlow, HandlerError> {
    if tool_calls_count != 1 {
        append_tool_result(
            deps,
            conversation,
            state,
            call.call_id().clone(),
            call.name(),
            "compact must be the only tool call in a step".to_owned(),
            true,
            Vec::new(),
        )?;
        return Ok(EffectFlow::Continue);
    }
    let run_id = active_run_id(state)?;
    let next_sequence = state.next_sequence;
    let synthetic_id = EntryId::new(format!("e{next_sequence}")).map_err(map_id_error)?;
    let config = deps.config();
    let profile = config.agent_profile(conversation.as_str());
    let policy = config.tool_output_policy();
    let limits = profile.model_limits(config.model_limits);

    let first_plan = match plan_compact_window(
        &state.window,
        &run_id,
        &synthetic_id,
        call.call_id(),
        call.name(),
        "compaction done".to_owned(),
        keep,
        policy,
    ) {
        Ok(plan) => plan,
        Err(()) => {
            append_tool_result(
                deps,
                conversation,
                state,
                call.call_id().clone(),
                call.name(),
                "nothing to compact".to_owned(),
                true,
                Vec::new(),
            )?;
            return Ok(EffectFlow::Continue);
        }
    };
    let count = first_plan.summarized_entries().len();
    let final_text = if handoff {
        format!("compacted {count} entries into a handoff")
    } else {
        format!("compacted {count} entries into a checkpoint")
    };
    // Recompute the plan with the final ToolResult text so the summarizer sees the same text
    // that the archive will hold.
    let plan = match plan_compact_window(
        &state.window,
        &run_id,
        &synthetic_id,
        call.call_id(),
        call.name(),
        final_text.clone(),
        keep,
        policy,
    ) {
        Ok(plan) => plan,
        Err(()) => {
            append_tool_result(
                deps,
                conversation,
                state,
                call.call_id().clone(),
                call.name(),
                "nothing to compact".to_owned(),
                true,
                Vec::new(),
            )?;
            return Ok(EffectFlow::Continue);
        }
    };

    let model = match deps.models().model(&profile.model) {
        Ok(model) => model,
        Err(message) => {
            return fail_compact(ctx, deps, conversation, state, call, message);
        }
    };
    let summary_request = crate::compaction::summary_request(&plan, limits);
    let summary = match run_model(
        ctx,
        Arc::clone(&model),
        summary_request,
        "compact-summary",
        config.transient_retries,
    )
    .await
    {
        Ok(record) => reply_text(record),
        Err(error) => {
            return fail_compact(ctx, deps, conversation, state, call, error.to_string());
        }
    };
    let turn_context =
        if plan.turn_context_required() && !plan.request().turn_context_source_text().is_empty() {
            let request = crate::compaction::turn_context_request(&plan, limits);
            match run_model(
                ctx,
                model,
                request,
                "compact-turn-context",
                config.transient_retries,
            )
            .await
            {
                Ok(record) => Some(reply_text(record)),
                Err(error) => {
                    return fail_compact(ctx, deps, conversation, state, call, error.to_string());
                }
            }
        } else {
            None
        };

    append_tool_result(
        deps,
        conversation,
        state,
        call.call_id().clone(),
        call.name(),
        final_text,
        false,
        Vec::new(),
    )?;
    let summarized = plan.summarized_entries().to_vec();
    let kept_ids = plan.kept_verbatim_entries().to_vec();
    let kind = if handoff {
        EntryKind::Handoff {
            summary,
            summarized_entries: summarized,
            kept_entries: kept_ids.clone(),
            turn_context,
        }
    } else {
        EntryKind::Checkpoint {
            summary,
            summarized_entries: summarized,
            kept_entries: kept_ids.clone(),
            turn_context,
        }
    };
    let checkpoint_entry = append_simple(deps, conversation, state, kind)?;
    let old_window = std::mem::take(&mut state.window);
    state.window = apply_compaction_window(&checkpoint_entry, &kept_ids, &old_window);
    Ok(EffectFlow::Continue)
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_model::{Limits, ModelReply, StopReason, Usage};

    #[test]
    fn record_from_reply_preserves_text_reasoning_calls_and_usage() {
        let call = ToolCall::new(
            ToolCallId::new("call-1").expect("id"),
            "shell",
            r#"{"command":"ls"}"#,
        );
        let reply = ModelReply::new(
            "answer",
            Some("because".to_owned()),
            vec![call.clone()],
            Usage::new(10, 20, Some(5)),
            StopReason::ToolUse,
        );
        let record = record_from_reply(reply);
        assert_eq!(record.text, "answer");
        assert_eq!(record.reasoning.as_deref(), Some("because"));
        assert_eq!(record.tool_calls, vec![call]);
        assert_eq!(record.usage.input_tokens, 10);
        assert_eq!(record.usage.output_tokens, 20);
        assert_eq!(record.usage.cached_input_tokens, Some(5));
        assert_eq!(record.stop, "tool_use");
        let round_trip: ModelReplyRecord =
            serde_json::from_value(serde_json::to_value(&record).expect("serialize"))
                .expect("deserialize");
        assert_eq!(round_trip.text, "answer");
    }

    #[test]
    fn record_from_reply_labels_every_stop_reason() {
        let end = record_from_reply(ModelReply::text("x"));
        assert_eq!(end.stop, "end_turn");
        let max = record_from_reply(ModelReply::text("x").with_stop(StopReason::MaxTokens));
        assert_eq!(max.stop, "max_tokens");
        let other = record_from_reply(
            ModelReply::text("x").with_stop(StopReason::Other("weird".to_owned())),
        );
        assert_eq!(other.stop, "other: weird");
    }

    #[test]
    fn reply_text_discards_metadata() {
        let record = ModelReplyRecord {
            text: "summary".to_owned(),
            reasoning: Some("r".to_owned()),
            tool_calls: Vec::new(),
            usage: ModelUsageRecord::default(),
            stop: "end_turn".to_owned(),
        };
        assert_eq!(reply_text(record), "summary");
    }

    #[test]
    fn model_error_classification() {
        let missing = map_model_error(ModelError::MissingApiKey {
            name: "KEY".to_owned(),
        });
        assert!(format!("{missing:?}").contains("Terminal"));
        let provider = map_model_error(ModelError::Provider {
            message: "boom".to_owned(),
        });
        assert!(format!("{provider:?}").contains("Retryable"));
    }

    #[test]
    fn limits_are_constructible_for_summary_requests() {
        let limits = Limits::new(Some(100), None);
        assert_eq!(limits.max_output_tokens(), Some(100));
    }
}
