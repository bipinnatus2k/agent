//! Requests the runtime sends to a model when performing an agent-initiated Compaction.
//!
//! The plan comes from `agent-core`'s [`plan_compaction`](agent_core::plan_compaction); this
//! module only turns its [`SummaryRequest`](agent_core::SummaryRequest) into a provider-neutral
//! [`ModelRequest`]. It is pure and unit-tested.

use agent_core::{CARRY_FORWARD_INSTRUCTION, CompactionPlan};
use agent_model::{Limits, Message, ModelRequest};

/// System prompt for the main summary call.
pub(crate) const SUMMARY_SYSTEM_PROMPT: &str = "You summarize an earlier part of a conversation \
for the agent's own future context. Return only the summary text, preserving what the \
instructions say matters.";

/// System prompt for the optional separate current-turn context summary call.
pub(crate) const TURN_CONTEXT_SYSTEM_PROMPT: &str = "You summarize the current turn context of a \
conversation for the agent's own future context. Return only the summary text.";

/// Builds the main summarizer request from a Compaction plan.
///
/// The user message carries the agent's `instructions`, the fixed
/// [`CARRY_FORWARD_INSTRUCTION`] and the `previous_summary` when a previous Checkpoint exists,
/// the deterministic `source_text`, and (when non-empty) the `turn_context_source_text` that is
/// summarized separately.
pub(crate) fn summary_request(plan: &CompactionPlan, limits: Limits) -> ModelRequest {
    let request = plan.request();
    let mut text = String::new();
    text.push_str("Instructions for the summary:\n");
    if request.instructions().trim().is_empty() {
        text.push_str("(none)\n");
    } else {
        text.push_str(request.instructions());
        text.push('\n');
    }
    if !request.previous_summary().is_empty() {
        text.push('\n');
        text.push_str(CARRY_FORWARD_INSTRUCTION);
        text.push_str("\n\nPrevious summary:\n");
        text.push_str(request.previous_summary());
        text.push('\n');
    }
    text.push_str("\nTranscript:\n");
    text.push_str(request.source_text());
    if !request.turn_context_source_text().is_empty() {
        text.push_str("\n\nCurrent turn context (summarized separately):\n");
        text.push_str(request.turn_context_source_text());
    }
    ModelRequest::new(
        SUMMARY_SYSTEM_PROMPT,
        vec![Message::user(text)],
        Vec::new(),
        limits,
    )
}

/// Builds the optional separate summary request for the current turn context.
pub(crate) fn turn_context_request(plan: &CompactionPlan, limits: Limits) -> ModelRequest {
    let request = plan.request();
    ModelRequest::new(
        TURN_CONTEXT_SYSTEM_PROMPT,
        vec![Message::user(request.turn_context_source_text().to_owned())],
        Vec::new(),
        limits,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::{
        Entry, EntryId, EntryKind, EntryMeta, KeepSpec, Run, RunId, RunStatus, Transcript,
        plan_compaction,
    };

    fn id(value: &str) -> EntryId {
        EntryId::new(value).expect("id")
    }

    fn run(value: &str) -> RunId {
        RunId::new(value).expect("run id")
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

    fn transcript(entries: Vec<Entry>, runs: &[(&str, RunStatus)]) -> Transcript {
        let runs = runs
            .iter()
            .map(|(name, status)| Run::new(run(name), *status, None))
            .collect::<Vec<_>>();
        let mut transcript = Transcript::new();
        for item in runs {
            transcript.add_run(item).expect("run");
        }
        for entry in entries {
            transcript.append(entry).expect("append");
        }
        transcript
    }

    #[test]
    fn summary_request_includes_instructions_previous_summary_and_source() {
        // An earlier Checkpoint on the branch makes `previous_summary` non-empty.
        let e0 = user(0, None, "r0", "older message");
        let old = Entry::new(
            EntryMeta::new(id("e1"), Some(id("e0")), run("r0"), 1),
            EntryKind::Checkpoint {
                summary: "earlier summary".to_owned(),
                summarized_entries: vec![id("e0")],
                kept_entries: Vec::new(),
                turn_context: None,
            },
        );
        let e2 = user(2, Some("e1"), "r1", "hello");
        let e3 = assistant(3, Some("e2"), "r1", "world");
        let mut transcript = Transcript::new();
        transcript
            .add_run(Run::new(run("r0"), RunStatus::Completed, None))
            .expect("run");
        transcript
            .add_run(Run::new(run("r1"), RunStatus::Active, None))
            .expect("run");
        transcript.append(e0).expect("e0");
        transcript.append(old).expect("old");
        transcript.append(e2).expect("e2");
        transcript.append(e3).expect("e3");
        let keep = KeepSpec::new(Vec::new(), "keep the greeting");
        let plan = plan_compaction(&transcript, &id("e3"), &keep).expect("plan");
        let request = summary_request(&plan, Limits::default());
        let text = request
            .messages()
            .first()
            .and_then(Message::text)
            .expect("user message");
        assert!(text.contains("keep the greeting"));
        assert!(text.contains(CARRY_FORWARD_INSTRUCTION));
        assert!(text.contains("earlier summary"));
        assert!(text.contains("hello"));
        assert!(text.contains("world"));
        assert!(!plan.turn_context_required());
        assert!(request.tools().is_empty());
    }

    #[test]
    fn turn_context_request_is_built_when_a_cut_splits_a_turn() {
        let t = transcript(
            vec![
                user(0, None, "r0", "first"),
                assistant(1, Some("e0"), "r0", "second"),
                user(2, Some("e1"), "r0", "kept verbatim"),
            ],
            &[("r0", RunStatus::Active)],
        );
        let keep = KeepSpec::new(vec![id("e2")], "short");
        let plan = plan_compaction(&t, &id("e2"), &keep).expect("plan");
        assert!(plan.turn_context_required());
        assert_eq!(plan.kept_verbatim_entries(), &[id("e2")]);
        assert_eq!(plan.summarized_entries(), &[id("e0"), id("e1")]);

        let main = summary_request(&plan, Limits::default());
        let main_text = main
            .messages()
            .first()
            .and_then(Message::text)
            .expect("user message");
        assert!(main_text.contains("kept verbatim"));
        assert!(main_text.contains("summarized separately"));

        let turn = turn_context_request(&plan, Limits::default());
        assert_eq!(turn.system(), TURN_CONTEXT_SYSTEM_PROMPT);
        assert_eq!(
            turn.messages().first().and_then(Message::text),
            Some("e2: kept verbatim")
        );
    }
}
