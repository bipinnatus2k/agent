//! Deterministic Compaction planning that never modifies a Transcript.

use std::collections::{HashMap, HashSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ids::EntryId;
use crate::transcript::{
    ContextEntry, EntryKind, ModelContext, ToolOutputPolicy, Transcript, TranscriptError,
    build_model_context_with_policy,
};

/// An error raised while planning Compaction.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CompactionError {
    /// The requested branch could not be found or validated.
    #[error(transparent)]
    Transcript(#[from] TranscriptError),
    /// The retention request includes an Entry outside the visible branch context.
    #[error("retained Entry `{0}` is not in the selected model context")]
    RetainedEntryOffBranch(EntryId),
    /// The selected branch has nothing eligible to summarize.
    #[error("there are no entries to summarize before the retained suffix")]
    NothingToSummarize,
}

/// Agent-authored description of what should remain visible after Compaction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[schemars(rename = "CompactionKeepSpec")]
pub struct KeepSpec {
    #[serde(default)]
    retain_verbatim: HashSet<EntryId>,
    #[serde(default)]
    instructions: String,
}

impl KeepSpec {
    /// Creates a keep request from exact Entry ids and summarizer instructions.
    pub fn new(
        retain_verbatim: impl IntoIterator<Item = EntryId>,
        instructions: impl Into<String>,
    ) -> Self {
        Self {
            retain_verbatim: retain_verbatim.into_iter().collect(),
            instructions: instructions.into(),
        }
    }

    /// Returns the Entry ids that must remain verbatim.
    pub fn retained_entries(&self) -> &HashSet<EntryId> {
        &self.retain_verbatim
    }

    /// Returns agent-authored instructions for the summary.
    pub fn instructions(&self) -> &str {
        &self.instructions
    }
}

/// A complete Compaction proposal that leaves the source Transcript unchanged.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CompactionPlan {
    summarized: Vec<EntryId>,
    kept_verbatim: Vec<EntryId>,
    cut_after: Option<EntryId>,
    turn_context_required: bool,
    request: SummaryRequest,
}

impl CompactionPlan {
    /// Returns Entries to be represented by a Checkpoint summary.
    pub fn summarized_entries(&self) -> &[EntryId] {
        &self.summarized
    }
    /// Returns Entries retained as original context after the Checkpoint.
    pub fn kept_verbatim_entries(&self) -> &[EntryId] {
        &self.kept_verbatim
    }
    /// Returns the last summarized Entry in the selected context order.
    pub fn cut_after(&self) -> Option<&EntryId> {
        self.cut_after.as_ref()
    }
    /// Reports whether the summary request needs separate current-turn context.
    pub fn turn_context_required(&self) -> bool {
        self.turn_context_required
    }
    /// Returns the description a summarizer needs.
    pub fn request(&self) -> &SummaryRequest {
        &self.request
    }
}

/// Summarizer input with safe, ordered source entries and the agent's intent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SummaryRequest {
    instructions: String,
    summarized_entries: Vec<EntryId>,
    turn_context_entries: Vec<EntryId>,
    source_text: String,
    turn_context_source_text: String,
    #[serde(default)]
    previous_summary: String,
}

impl SummaryRequest {
    /// Returns the retention instructions.
    pub fn instructions(&self) -> &str {
        &self.instructions
    }
    /// Returns entries included in the main summary.
    pub fn summarized_entries(&self) -> &[EntryId] {
        &self.summarized_entries
    }
    /// Returns entries needing an independent turn-context summary.
    pub fn turn_context_entries(&self) -> &[EntryId] {
        &self.turn_context_entries
    }
    /// Returns a deterministic text rendering of entries to summarize.
    pub fn source_text(&self) -> &str {
        &self.source_text
    }
    /// Returns a separate rendering of retained entries in the same Run when a cut splits a turn.
    pub fn turn_context_source_text(&self) -> &str {
        &self.turn_context_source_text
    }
    /// Returns the previous Checkpoint summary to fold into the new summary.
    ///
    /// This is the agent's own earlier summary, not the text shown to the summarizer model: the
    /// caller decides how to present it. When no earlier Checkpoint is on the branch it is empty.
    pub fn previous_summary(&self) -> &str {
        &self.previous_summary
    }
}

/// The standing instruction that tells a summarizer how to treat [`SummaryRequest::previous_summary`].
///
/// A request carries three independent texts: the agent's own instructions
/// ([`SummaryRequest::instructions`]), this fixed instruction, and the earlier summary itself.
/// The runtime's wording stays out of the agent's text so that `instructions` remains exactly
/// what the agent wrote, and the caller may translate or replace this wording for its model.
pub const CARRY_FORWARD_INSTRUCTION: &str =
    "Carry forward what still matters from the previous summary.";

/// Plans Compaction over the model-visible context of one selected branch.
pub fn plan_compaction(
    transcript: &Transcript,
    leaf: &EntryId,
    keep: &KeepSpec,
) -> Result<CompactionPlan, CompactionError> {
    plan_compaction_with_policy(transcript, leaf, keep, ToolOutputPolicy::default())
}

/// Plans Compaction using an explicit threshold for large tool outputs.
pub fn plan_compaction_with_policy(
    transcript: &Transcript,
    leaf: &EntryId,
    keep: &KeepSpec,
    policy: ToolOutputPolicy,
) -> Result<CompactionPlan, CompactionError> {
    let context = build_model_context_with_policy(transcript, leaf, policy)?;
    plan_for_context(&context, keep)
}

fn plan_for_context(
    context: &ModelContext,
    keep: &KeepSpec,
) -> Result<CompactionPlan, CompactionError> {
    let entries = context.entries();
    let context_ids: HashSet<&EntryId> = entries.iter().map(|entry| entry.id()).collect();
    let positions = entries
        .iter()
        .enumerate()
        .map(|(index, entry)| (entry.id().clone(), index))
        .collect::<HashMap<_, _>>();
    for id in &keep.retain_verbatim {
        if !context_ids.contains(id) {
            return Err(CompactionError::RetainedEntryOffBranch(id.clone()));
        }
    }

    let previous_summary = entries
        .iter()
        .rev()
        .find_map(|entry| match entry.kind() {
            EntryKind::Checkpoint { summary, .. } => Some(summary.clone()),
            _ => None,
        })
        .unwrap_or_default();
    let mut retained = keep.retain_verbatim.clone();
    // A previous Checkpoint must be folded into the new summary, never retained as a
    // second visible summary. Handoffs also remain part of summarized history.
    retained.retain(|id| {
        !positions.get(id).is_some_and(|index| {
            matches!(
                entries[*index].kind(),
                EntryKind::Checkpoint { .. } | EntryKind::Handoff { .. }
            )
        })
    });
    expand_retained_tool_batches(entries, &mut retained);
    let mut call_results = HashMap::<_, Vec<usize>>::new();
    for (index, entry) in entries.iter().enumerate() {
        if let EntryKind::ToolResult { call_id, .. } = entry.kind() {
            call_results.entry(call_id.clone()).or_default().push(index);
        }
    }
    let mut cut = retained
        .iter()
        .filter_map(|id| positions.get(id).copied())
        .min()
        .unwrap_or(entries.len());
    loop {
        let prior = cut;
        for (call_index, entry) in entries.iter().enumerate() {
            let EntryKind::AssistantMessage { tool_calls, .. } = entry.kind() else {
                continue;
            };
            for call in tool_calls {
                let result_indexes = call_results.get(call.call_id());
                let crosses_cut = result_indexes.is_some_and(|indexes| {
                    call_index < cut && indexes.iter().any(|index| *index >= cut)
                });
                let result_is_pending = result_indexes.is_none();
                if crosses_cut || (call_index < cut && result_is_pending) {
                    cut = cut.min(call_index);
                }
            }
        }
        if cut == prior {
            break;
        }
    }
    let summarized = (0..cut).collect::<Vec<_>>();
    let kept_indexes = (cut..entries.len()).collect::<Vec<_>>();
    let summarized_runs: HashSet<_> = summarized
        .iter()
        .map(|index| entries[*index].run_id().clone())
        .collect();
    let turn_context_indexes = kept_indexes
        .iter()
        .copied()
        .filter(|index| summarized_runs.contains(entries[*index].run_id()))
        .collect::<Vec<_>>();
    let summaries = summarized
        .iter()
        .map(|index| entries[*index].id().clone())
        .collect::<Vec<_>>();
    let kept = kept_indexes
        .iter()
        .map(|index| entries[*index].id().clone())
        .collect::<Vec<_>>();
    let turn_context = turn_context_indexes
        .iter()
        .map(|index| entries[*index].id().clone())
        .collect::<Vec<_>>();
    let render_entries = |indexes: &[usize]| {
        indexes
            .iter()
            .map(|index| {
                format!(
                    "{}: {}",
                    entries[*index].id(),
                    render_entry(&entries[*index])
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    let source_text = render_entries(&summarized);
    let turn_context_source_text = render_entries(&turn_context_indexes);
    let request = SummaryRequest {
        instructions: keep.instructions.clone(),
        summarized_entries: summaries.clone(),
        turn_context_entries: turn_context,
        source_text,
        turn_context_source_text,
        previous_summary,
    };
    let cut_after = summaries.last().cloned();
    Ok(CompactionPlan {
        summarized: summaries,
        kept_verbatim: kept,
        cut_after,
        turn_context_required: !request.turn_context_entries.is_empty(),
        request,
    })
}

fn expand_retained_tool_batches(entries: &[ContextEntry], retained: &mut HashSet<EntryId>) {
    let mut results_by_call = HashMap::<crate::ids::ToolCallId, Vec<EntryId>>::new();
    for entry in entries {
        if let EntryKind::ToolResult { call_id, .. } = entry.kind() {
            results_by_call
                .entry(call_id.clone())
                .or_default()
                .push(entry.id().clone());
        }
    }
    let mut additions = Vec::new();
    for entry in entries {
        let EntryKind::AssistantMessage { tool_calls, .. } = entry.kind() else {
            continue;
        };
        let result_ids = tool_calls
            .iter()
            .filter_map(|call| results_by_call.get(call.call_id()))
            .flatten()
            .cloned()
            .collect::<Vec<_>>();
        if retained.contains(entry.id()) || result_ids.iter().any(|id| retained.contains(id)) {
            additions.push(entry.id().clone());
            additions.extend(result_ids);
        }
    }
    retained.extend(additions);
}

/// Renders one context Entry for the summarizer.
///
/// An image is described, never shown: the summarizer receives its mime type and size, and a
/// note that the content itself is unavailable, so it cannot pretend to have seen the picture.
/// The image bytes stay in the archive and are never read here.
fn render_entry(entry: &ContextEntry) -> String {
    let mut rendered = render_kind(entry.kind());
    for image in entry.tool_images() {
        rendered.push_str(&format!(
            "\n[Image returned: {} ({} bytes); image content is not included in this summary]",
            image.mime_type(),
            image.original_bytes()
        ));
    }
    rendered
}

fn render_kind(kind: &EntryKind) -> String {
    match kind {
        EntryKind::UserMessage { text } | EntryKind::SystemNote { text } => text.clone(),
        EntryKind::AssistantMessage {
            text,
            reasoning,
            tool_calls,
        } => format!(
            "{text}{}{}",
            reasoning
                .as_ref()
                .map_or(String::new(), |value| format!("\nReasoning: {value}")),
            tool_calls
                .iter()
                .map(|call| format!("\nTool call {} {}", call.name(), call.arguments()))
                .collect::<String>()
        ),
        EntryKind::ToolResult {
            tool_name, output, ..
        } => format!("Tool result from {tool_name}: {}", output.visible_text()),
        EntryKind::Checkpoint { summary, .. } => format!("Checkpoint: {summary}"),
        EntryKind::Handoff { summary, .. } => format!("Handoff: {summary}"),
        EntryKind::Attention { prompt, .. } => format!("Attention: {prompt}"),
        EntryKind::Answer { answer, .. } => format!("Answer: {answer:?}"),
        EntryKind::ChildSpawned { request, .. } => format!("Child spawned: {request}"),
        EntryKind::ChildReported { report, .. } => format!("Child report: {report}"),
        EntryKind::Unknown => "Unknown Entry kind".to_owned(),
    }
}

/// Estimates tokens for a summarizer source using the conservative chars/4 heuristic.
pub fn estimate_summary_tokens(request: &SummaryRequest) -> usize {
    request
        .source_text
        .chars()
        .count()
        .saturating_add(request.previous_summary.chars().count())
        .saturating_add(request.turn_context_source_text.chars().count())
        .saturating_add(request.instructions.chars().count())
        .saturating_add(3)
        / 4
}
