use std::collections::HashSet;
use std::time::{Duration, Instant};

use agent_core::{
    AnswerValue, AttentionId, AttentionKind, CARRY_FORWARD_INSTRUCTION, CompactionError,
    Conversation, ConversationId, DEFAULT_LARGE_OUTPUT_THRESHOLD, DEFAULT_OUTPUT_PREVIEW_BYTES,
    Entry, EntryId, EntryKind, EntryMeta, IMAGE_CONTEXT_TOKEN_ALLOWANCE, IdGenerator, ImageRef,
    Input, InputRouting, KeepSpec, OutputRef, PermissionRule, RuleSet, Run, RunId, RunStatus,
    StepStatus, ToolCall, ToolCallId, ToolOutput, ToolOutputPolicy, Transcript, TranscriptError,
    Verdict, build_model_context, can_compact_branch, decide_step_status, estimate_context_tokens,
    plan_compaction, route_input, tighten_verdict,
};

fn ident<T>(value: &str, make: impl FnOnce(String) -> Result<T, agent_core::IdError>) -> T {
    make(value.to_owned()).expect("fixture identifiers are valid")
}

fn entry_id(value: &str) -> EntryId {
    ident(value, EntryId::new)
}
fn run_id(value: &str) -> RunId {
    ident(value, RunId::new)
}
fn call_id(value: &str) -> ToolCallId {
    ident(value, ToolCallId::new)
}
fn attention_id(value: &str) -> AttentionId {
    ident(value, AttentionId::new)
}
fn conversation_id(value: &str) -> ConversationId {
    ident(value, ConversationId::new)
}

fn transcript() -> (Transcript, RunId) {
    let mut transcript = Transcript::new();
    let run = run_id("run");
    transcript
        .add_run(Run::new(run.clone(), RunStatus::Active, None))
        .expect("new Run");
    (transcript, run)
}

fn append(
    transcript: &mut Transcript,
    run: &RunId,
    id: &str,
    parent: Option<&str>,
    kind: EntryKind,
) {
    let sequence = transcript.entries().len() as u64;
    transcript
        .append(Entry::new(
            EntryMeta::new(entry_id(id), parent.map(entry_id), run.clone(), sequence),
            kind,
        ))
        .expect("valid append");
}

fn image(reference: &str, mime_type: &str, original_bytes: usize) -> ImageRef {
    ImageRef::new(ident(reference, OutputRef::new), mime_type, original_bytes)
        .expect("image fixture is valid")
}

fn append_read_result(
    transcript: &mut Transcript,
    run: &RunId,
    id: &str,
    parent: Option<&str>,
    call: &str,
    text: &str,
    images: Vec<ImageRef>,
) {
    let sequence = transcript.entries().len() as u64;
    transcript
        .append(Entry::new_with_images(
            EntryMeta::new(entry_id(id), parent.map(entry_id), run.clone(), sequence),
            EntryKind::tool_result(
                call_id(call),
                "read",
                ToolOutput::Inline {
                    text: text.to_owned(),
                },
                false,
            ),
            images,
        ))
        .expect("valid tool-result append");
}

#[test]
fn conversation_keeps_parent_and_transcript_behind_accessors() {
    let parent = conversation_id("parent");
    let child =
        Conversation::child(conversation_id("child"), parent.clone()).expect("non-self Parent");
    assert_eq!(child.parent_id(), Some(&parent));
    assert!(child.transcript().entries().is_empty());
    assert!(Conversation::from_parts(parent.clone(), Some(parent), Transcript::new()).is_err());
}

#[test]
fn empty_transcript_has_no_branch_and_context() {
    let empty = Transcript::new();
    assert!(empty.entries().is_empty());
    assert!(empty.leaves().is_empty());
    assert!(empty.branch(&entry_id("missing")).is_err());
    assert_eq!(decide_step_status(&empty, None), StepStatus::Idle);
    let (active_transcript, _) = transcript();
    assert_eq!(
        decide_step_status(&active_transcript, None),
        StepStatus::Running
    );
}

#[test]
fn transcript_rejects_unknown_parent_and_non_monotonic_sequence() {
    let (mut transcript, run) = transcript();
    let orphan = Entry::new(
        EntryMeta::new(
            entry_id("orphan"),
            Some(entry_id("missing")),
            run.clone(),
            0,
        ),
        EntryKind::UserMessage {
            text: "x".to_owned(),
        },
    );
    assert!(matches!(
        transcript.append(orphan),
        Err(TranscriptError::UnknownParent(_))
    ));
    let wrong_sequence = Entry::new(
        EntryMeta::new(entry_id("root"), None, run, 2),
        EntryKind::UserMessage {
            text: "x".to_owned(),
        },
    );
    assert!(matches!(
        transcript.append(wrong_sequence),
        Err(TranscriptError::InvalidSequence { .. })
    ));
}

#[test]
fn run_lifecycle_allows_only_one_active_run_and_terminal_transition() {
    let (mut transcript, run) = transcript();
    assert!(
        transcript
            .add_run(Run::new(run_id("second"), RunStatus::Active, None))
            .is_err()
    );
    transcript
        .finish_run(&run, RunStatus::Completed)
        .expect("finish active Run");
    assert!(transcript.finish_run(&run, RunStatus::Failed).is_err());
    transcript
        .add_run(Run::new(run_id("second"), RunStatus::Active, None))
        .expect("new Run after completion");
}

#[test]
fn context_only_includes_the_selected_branch_and_latest_checkpoint() {
    let (mut transcript, run) = transcript();
    append(
        &mut transcript,
        &run,
        "root",
        None,
        EntryKind::UserMessage {
            text: "base".to_owned(),
        },
    );
    append(
        &mut transcript,
        &run,
        "left",
        Some("root"),
        EntryKind::UserMessage {
            text: "left branch".to_owned(),
        },
    );
    append(
        &mut transcript,
        &run,
        "right",
        Some("root"),
        EntryKind::UserMessage {
            text: "right branch".to_owned(),
        },
    );
    append(
        &mut transcript,
        &run,
        "checkpoint",
        Some("right"),
        EntryKind::Checkpoint {
            summary: "summary".to_owned(),
            summarized_entries: vec![],
            kept_entries: vec![],
            turn_context: None,
        },
    );
    append(
        &mut transcript,
        &run,
        "after",
        Some("checkpoint"),
        EntryKind::SystemNote {
            text: "tail".to_owned(),
        },
    );
    let context =
        build_model_context(&transcript, &entry_id("after")).expect("selected branch exists");
    assert_eq!(
        context
            .entries()
            .iter()
            .map(|item| item.id().as_str())
            .collect::<Vec<_>>(),
        vec!["checkpoint", "after"]
    );
    assert_eq!(
        context.checkpoint().map(EntryId::as_str),
        Some("checkpoint")
    );
    assert!(
        !context
            .entries()
            .iter()
            .any(|item| item.id().as_str() == "left")
    );
}

#[test]
fn checkpoint_restores_explicitly_kept_entries_into_model_context() {
    let (mut transcript, run) = transcript();
    append(
        &mut transcript,
        &run,
        "old",
        None,
        EntryKind::UserMessage {
            text: "original task".to_owned(),
        },
    );
    append(
        &mut transcript,
        &run,
        "assistant",
        Some("old"),
        EntryKind::AssistantMessage {
            text: "done".to_owned(),
            reasoning: None,
            tool_calls: vec![],
        },
    );
    append(
        &mut transcript,
        &run,
        "checkpoint",
        Some("assistant"),
        EntryKind::Checkpoint {
            summary: "prior work".to_owned(),
            summarized_entries: vec![entry_id("assistant")],
            kept_entries: vec![entry_id("old")],
            turn_context: None,
        },
    );
    append(
        &mut transcript,
        &run,
        "latest",
        Some("checkpoint"),
        EntryKind::SystemNote {
            text: "later".to_owned(),
        },
    );
    let context = build_model_context(&transcript, &entry_id("latest")).expect("context");
    assert_eq!(
        context
            .entries()
            .iter()
            .map(|entry| entry.id().as_str())
            .collect::<Vec<_>>(),
        vec!["checkpoint", "old", "latest"]
    );
    assert!(
        context.entries()[1].kind()
            == &EntryKind::UserMessage {
                text: "original task".to_owned()
            }
    );
}

#[test]
fn large_tool_result_is_presented_as_preview_and_reference() {
    let full = format!(
        "HEAD_MARKER{}TAIL_ERROR_AT_END",
        "x".repeat(DEFAULT_LARGE_OUTPUT_THRESHOLD + 1)
    );
    let (output, full_for_external_storage) = ToolOutput::from_text(
        full.clone(),
        ident("blob", OutputRef::new),
        ToolOutputPolicy::default(),
    );
    assert!(output.is_external());
    assert_eq!(full_for_external_storage.as_deref(), Some(full.as_str()));
    assert_eq!(output.visible_text().len(), DEFAULT_OUTPUT_PREVIEW_BYTES);
    assert!(output.visible_text().contains("HEAD_MARKER"));
    assert!(output.visible_text().contains("TAIL_ERROR_AT_END"));
    assert!(output.visible_text().contains("blob"));
    let (utf8_output, utf8_external) = ToolOutput::from_text(
        "ééé".to_owned(),
        ident("utf8", OutputRef::new),
        ToolOutputPolicy::new(2, 1),
    );
    assert_eq!(utf8_external.as_deref(), Some("ééé"));
    assert!(utf8_output.visible_text().len() <= 1);
    assert!(std::str::from_utf8(utf8_output.visible_text().as_bytes()).is_ok());
    let (small_output, no_external) = ToolOutput::from_text(
        "ok".to_owned(),
        ident("small", OutputRef::new),
        ToolOutputPolicy::new(2, 1),
    );
    assert!(matches!(small_output, ToolOutput::Inline { .. }));
    assert!(no_external.is_none());
    assert_eq!(
        output,
        ToolOutput::External {
            preview: output.visible_text().to_owned(),
            reference: ident("blob", OutputRef::new),
            original_bytes: full.len()
        }
    );
    let (_, run) = transcript();
    let mut transcript = Transcript::new();
    transcript
        .add_run(Run::new(run.clone(), RunStatus::Active, None))
        .expect("Run");
    let sequence = transcript.entries().len() as u64;
    let appended = transcript
        .append_with_policy(
            Entry::new(
                EntryMeta::new(entry_id("tool"), None, run.clone(), sequence),
                EntryKind::ToolResult {
                    call_id: call_id("c"),
                    tool_name: "read".to_owned(),
                    output: ToolOutput::Inline { text: full },
                    failed: false,
                },
            ),
            ToolOutputPolicy::default(),
        )
        .expect("append converts full output into external payload");
    assert_eq!(appended.len(), 1);
    assert_eq!(appended[0].0.as_str(), "entry:tool");
    assert_eq!(
        appended[0].1.len(),
        DEFAULT_LARGE_OUTPUT_THRESHOLD + "HEAD_MARKER".len() + "TAIL_ERROR_AT_END".len() + 1
    );
    let context = build_model_context(&transcript, &entry_id("tool")).expect("context");
    let EntryKind::ToolResult { output, .. } = context.entries()[0].kind() else {
        panic!("tool result expected")
    };
    assert!(output.is_external());
    assert!(output.visible_text().contains("HEAD_MARKER"));
    assert!(output.visible_text().contains("TAIL_ERROR_AT_END"));
    assert!(output.visible_text().contains("entry:tool"));
}

#[test]
fn compaction_after_checkpoint_also_folds_in_the_previous_summary() {
    let (mut transcript, run) = transcript();
    append(
        &mut transcript,
        &run,
        "one",
        None,
        EntryKind::UserMessage {
            text: "one".to_owned(),
        },
    );
    append(
        &mut transcript,
        &run,
        "cp1",
        Some("one"),
        EntryKind::Checkpoint {
            summary: "first".to_owned(),
            summarized_entries: vec![entry_id("one")],
            kept_entries: vec![],
            turn_context: None,
        },
    );
    append(
        &mut transcript,
        &run,
        "two",
        Some("cp1"),
        EntryKind::UserMessage {
            text: "two".to_owned(),
        },
    );
    let before = transcript.clone();
    let plan = plan_compaction(
        &transcript,
        &entry_id("two"),
        &KeepSpec::new([], "retain the task goal"),
    )
    .expect("plan");
    assert_eq!(
        plan.summarized_entries()
            .iter()
            .map(EntryId::as_str)
            .collect::<Vec<_>>(),
        vec!["cp1", "two"]
    );
    assert_eq!(plan.request().instructions(), "retain the task goal");
    // The previous Checkpoint is handed over on its own; the agent's instructions stay verbatim.
    assert_eq!(plan.request().previous_summary(), "first");
    assert_eq!(
        CARRY_FORWARD_INSTRUCTION,
        "Carry forward what still matters from the previous summary."
    );
    assert!(transcript == before);
    let checkpoint = Entry::new(
        EntryMeta::new(entry_id("cp2"), Some(entry_id("two")), run.clone(), 3),
        EntryKind::Checkpoint {
            summary: "second".to_owned(),
            summarized_entries: plan.summarized_entries().to_vec(),
            kept_entries: plan.kept_verbatim_entries().to_vec(),
            turn_context: None,
        },
    );
    transcript.append(checkpoint).expect("second checkpoint");
    append(
        &mut transcript,
        &run,
        "three",
        Some("cp2"),
        EntryKind::UserMessage {
            text: "three".to_owned(),
        },
    );
    let second_plan = plan_compaction(
        &transcript,
        &entry_id("three"),
        &KeepSpec::new([], "keep essentials"),
    )
    .expect("second Compaction plan");
    assert_eq!(
        second_plan.summarized_entries(),
        &[entry_id("cp2"), entry_id("three")]
    );
    assert_eq!(second_plan.request().previous_summary(), "second");
    assert!(
        second_plan
            .summarized_entries()
            .iter()
            .all(|id| id != &entry_id("one") && id != &entry_id("two"))
    );
    transcript
        .append(Entry::new(
            EntryMeta::new(entry_id("cp3"), Some(entry_id("three")), run.clone(), 5),
            EntryKind::Checkpoint {
                summary: "third".to_owned(),
                summarized_entries: second_plan.summarized_entries().to_vec(),
                kept_entries: second_plan.kept_verbatim_entries().to_vec(),
                turn_context: None,
            },
        ))
        .expect("third checkpoint");
    let context = build_model_context(&transcript, &entry_id("cp3")).expect("third context");
    assert_eq!(context.entries().len(), 1);
    assert_eq!(context.entries()[0].id(), &entry_id("cp3"));
}

#[test]
fn compaction_retains_requested_suffix_and_requests_turn_context_when_cut_splits_turn() {
    let (mut transcript, run) = transcript();
    append(
        &mut transcript,
        &run,
        "user",
        None,
        EntryKind::UserMessage {
            text: "goal".to_owned(),
        },
    );
    append(
        &mut transcript,
        &run,
        "assistant",
        Some("user"),
        EntryKind::AssistantMessage {
            text: "answer".to_owned(),
            reasoning: None,
            tool_calls: vec![],
        },
    );
    append(
        &mut transcript,
        &run,
        "last",
        Some("assistant"),
        EntryKind::SystemNote {
            text: "latest".to_owned(),
        },
    );
    let plan = plan_compaction(
        &transcript,
        &entry_id("last"),
        &KeepSpec::new([entry_id("assistant")], "keep response"),
    )
    .expect("plan");
    assert_eq!(plan.summarized_entries(), &[entry_id("user")]);
    assert_eq!(
        plan.kept_verbatim_entries(),
        &[entry_id("assistant"), entry_id("last")]
    );
    assert!(plan.turn_context_required());
    assert_eq!(
        plan.request().turn_context_entries(),
        &[entry_id("assistant"), entry_id("last")]
    );
    assert!(plan.request().turn_context_source_text().contains("answer"));
}

#[test]
fn compaction_never_splits_a_tool_call_from_its_result() {
    let (mut transcript, run) = transcript();
    append(
        &mut transcript,
        &run,
        "user",
        None,
        EntryKind::UserMessage {
            text: "do work".to_owned(),
        },
    );
    append(
        &mut transcript,
        &run,
        "assistant",
        Some("user"),
        EntryKind::AssistantMessage {
            text: String::new(),
            reasoning: None,
            tool_calls: vec![ToolCall::new(call_id("call"), "shell", "{}")],
        },
    );
    append(
        &mut transcript,
        &run,
        "result",
        Some("assistant"),
        EntryKind::ToolResult {
            call_id: call_id("call"),
            tool_name: "shell".to_owned(),
            output: ToolOutput::Inline {
                text: "done".to_owned(),
            },
            failed: false,
        },
    );
    append(
        &mut transcript,
        &run,
        "tail",
        Some("result"),
        EntryKind::UserMessage {
            text: "next".to_owned(),
        },
    );
    let plan = plan_compaction(
        &transcript,
        &entry_id("tail"),
        &KeepSpec::new([entry_id("result")], "retain tool result"),
    )
    .expect("plan");
    assert!(
        plan.kept_verbatim_entries()
            .contains(&entry_id("assistant"))
    );
    assert!(plan.kept_verbatim_entries().contains(&entry_id("result")));
    assert!(!plan.summarized_entries().contains(&entry_id("assistant")));
}

#[test]
fn estimation_and_compactability_cover_empty_and_nonempty_cases() {
    let (mut transcript, run) = transcript();
    append(
        &mut transcript,
        &run,
        "message",
        None,
        EntryKind::UserMessage {
            text: "abcdefgh".to_owned(),
        },
    );
    let context = build_model_context(&transcript, &entry_id("message")).expect("context");
    assert!(estimate_context_tokens(&context) >= 2);
    assert!(
        can_compact_branch(&transcript, &entry_id("message"), &HashSet::new()).expect("branch")
    );
    assert!(
        !can_compact_branch(
            &transcript,
            &entry_id("message"),
            &HashSet::from([entry_id("message")])
        )
        .expect("branch")
    );
}

#[test]
fn steer_while_idle_is_a_new_run_and_running_steer_is_deferred() {
    let steer = Input::Message {
        text: "change direction".to_owned(),
        steer: true,
    };
    assert_eq!(route_input(StepStatus::Idle, &steer), InputRouting::NewRun);
    assert_eq!(
        route_input(StepStatus::Running, &steer),
        InputRouting::Steer
    );
    let followup = Input::Message {
        text: "later".to_owned(),
        steer: false,
    };
    assert_eq!(
        route_input(StepStatus::WaitingOnHands, &followup),
        InputRouting::FollowUp
    );
}

#[test]
fn status_tracks_tool_wait_attention_answer_and_failure() {
    let (mut transcript, run) = transcript();
    append(
        &mut transcript,
        &run,
        "assistant",
        None,
        EntryKind::AssistantMessage {
            text: String::new(),
            reasoning: None,
            tool_calls: vec![ToolCall::new(call_id("c"), "read", "{}")],
        },
    );
    assert_eq!(
        decide_step_status(&transcript, Some(&entry_id("assistant"))),
        StepStatus::WaitingOnHands
    );
    append(
        &mut transcript,
        &run,
        "result",
        Some("assistant"),
        EntryKind::ToolResult {
            call_id: call_id("c"),
            tool_name: "read".to_owned(),
            output: ToolOutput::Inline {
                text: "ok".to_owned(),
            },
            failed: false,
        },
    );
    append(
        &mut transcript,
        &run,
        "attention",
        Some("result"),
        EntryKind::Attention {
            id: attention_id("a"),
            prompt: "approve?".to_owned(),
            kind: AttentionKind::Approval,
        },
    );
    assert_eq!(
        decide_step_status(&transcript, Some(&entry_id("attention"))),
        StepStatus::WaitingOnHuman
    );
    append(
        &mut transcript,
        &run,
        "answer",
        Some("attention"),
        EntryKind::Answer {
            attention_id: attention_id("a"),
            answer: AnswerValue::Approved,
        },
    );
    assert_eq!(
        decide_step_status(&transcript, Some(&entry_id("answer"))),
        StepStatus::Running
    );
}

#[test]
fn glob_rules_use_the_most_specific_match_and_plugins_cannot_loosen() {
    let rules = RuleSet::new(
        vec![
            PermissionRule::new("shell:*", Verdict::Ask).expect("rule"),
            PermissionRule::new("shell:read", Verdict::Deny).expect("rule"),
            PermissionRule::new("shell:read*", Verdict::Auto).expect("rule"),
        ],
        Verdict::Auto,
    )
    .expect("ruleset");
    assert_eq!(rules.verdict_for("shell:read"), Verdict::Deny);
    assert_eq!(rules.verdict_for("shell:write"), Verdict::Ask);
    assert_eq!(rules.verdict_for("browser:open"), Verdict::Auto);
    assert_eq!(tighten_verdict(Verdict::Deny, Verdict::Auto), Verdict::Deny);
    assert_eq!(tighten_verdict(Verdict::Auto, Verdict::Ask), Verdict::Ask);
    assert_eq!(tighten_verdict(Verdict::Ask, Verdict::Deny), Verdict::Deny);
}

#[test]
fn ids_are_deterministic_and_user_constructed_ids_are_checked() {
    let mut ids = IdGenerator::new("test").expect("prefix");
    assert_eq!(
        ids.next_entry_id().expect("entry id").as_str(),
        "test-entry-0"
    );
    assert_eq!(ids.next_run_id().expect("Run id").as_str(), "test-run-1");
    assert!(EntryId::new("").is_err());
}

#[test]
fn invalid_keep_reference_is_reported() {
    let (mut transcript, run) = transcript();
    append(
        &mut transcript,
        &run,
        "only",
        None,
        EntryKind::UserMessage {
            text: "x".to_owned(),
        },
    );
    assert!(matches!(
        plan_compaction(
            &transcript,
            &entry_id("only"),
            &KeepSpec::new([entry_id("elsewhere")], "")
        ),
        Err(CompactionError::RetainedEntryOffBranch(_))
    ));
}

#[test]
fn transcript_indexes_rebuild_after_deserialization() {
    let (mut original, run) = transcript();
    append(
        &mut original,
        &run,
        "root",
        None,
        EntryKind::UserMessage {
            text: "root".to_owned(),
        },
    );
    append(
        &mut original,
        &run,
        "leaf",
        Some("root"),
        EntryKind::SystemNote {
            text: "leaf".to_owned(),
        },
    );
    let serialized = serde_json::to_string(&original).expect("serialize transcript");
    let value: serde_json::Value = serde_json::from_str(&serialized).expect("JSON");
    assert_eq!(value.as_object().expect("object").len(), 2);
    let mut restored: Transcript =
        serde_json::from_str(&serialized).expect("deserialize transcript");
    assert_eq!(
        restored
            .entry(&entry_id("leaf"))
            .expect("indexed entry")
            .meta()
            .sequence(),
        1
    );
    assert_eq!(
        restored
            .branch(&entry_id("leaf"))
            .expect("indexed branch")
            .len(),
        2
    );
    let restored_context = build_model_context(&restored, &entry_id("leaf")).expect("context");
    assert_eq!(restored_context.entries().len(), 2);
    append(
        &mut restored,
        &run,
        "after",
        Some("leaf"),
        EntryKind::SystemNote {
            text: "after".to_owned(),
        },
    );
    assert!(restored.entry(&entry_id("after")).is_some());
}

#[test]
fn appending_twenty_thousand_entries_is_not_quadratic() {
    let (mut transcript, run) = transcript();
    let start = Instant::now();
    let count = 20_000;
    let mut one_thousand = None;
    let mut five_thousand = None;
    for index in 0..count {
        let id = format!("entry-{index}");
        let parent = (index > 0).then(|| entry_id(&format!("entry-{}", index - 1)));
        let entry = Entry::new(
            EntryMeta::new(entry_id(&id), parent, run.clone(), index as u64),
            EntryKind::SystemNote {
                text: "x".to_owned(),
            },
        );
        transcript.append(entry).expect("fast append");
        if index == 999 {
            one_thousand = Some(start.elapsed());
        } else if index == 4_999 {
            five_thousand = Some(start.elapsed());
        }
    }
    let elapsed = start.elapsed();
    eprintln!(
        "append timings cumulative: 1k={:?}, 5k={:?}, 20k={elapsed:?}",
        one_thousand.expect("1k sample"),
        five_thousand.expect("5k sample")
    );
    assert_eq!(transcript.entries().len(), count);
    assert!(elapsed < Duration::from_secs(20), "append took {elapsed:?}");
}

#[test]
fn tool_result_images_round_trip_through_append_and_model_context() {
    let (mut transcript, run) = transcript();
    let one = image("archive:one", "image/png", 128);
    let two_first = image("archive:two-a", "image/jpeg", 256);
    let two_second = image("archive:two-b", "image/webp", 512);
    append_read_result(
        &mut transcript,
        &run,
        "one",
        None,
        "call-1",
        "one image",
        vec![one.clone()],
    );
    transcript
        .append(Entry::tool_result_with_images(
            EntryMeta::new(entry_id("two"), Some(entry_id("one")), run.clone(), 1),
            call_id("call-2"),
            "read",
            ToolOutput::Inline {
                text: "two images".to_owned(),
            },
            vec![two_first.clone(), two_second.clone()],
            false,
        ))
        .expect("append a tool result with two images");

    let context = build_model_context(&transcript, &entry_id("two")).expect("context");
    assert_eq!(context.entries().len(), 2);
    assert_eq!(
        context.entries()[0].tool_images().to_vec(),
        vec![one.clone()]
    );
    assert_eq!(
        context.entries()[1].tool_images().to_vec(),
        vec![two_first.clone(), two_second.clone()]
    );

    let json = serde_json::to_string(&transcript).expect("serialize transcript");
    let restored: Transcript = serde_json::from_str(&json).expect("deserialize transcript");
    restored.validate().expect("stored images are valid");
    let restored_context = build_model_context(&restored, &entry_id("two")).expect("context");
    assert_eq!(
        restored_context.entries()[0].tool_images().to_vec(),
        vec![one]
    );
    assert_eq!(
        restored_context.entries()[1].tool_images().to_vec(),
        vec![two_first, two_second]
    );
}

#[test]
fn tool_result_with_text_and_an_image_keeps_both() {
    let (mut transcript, run) = transcript();
    let chart = image("archive:chart", "image/png", 2048);
    append_read_result(
        &mut transcript,
        &run,
        "result",
        None,
        "call",
        "chart: sales.png",
        vec![chart.clone()],
    );
    let context = build_model_context(&transcript, &entry_id("result")).expect("context");
    let EntryKind::ToolResult { output, .. } = context.entries()[0].kind() else {
        panic!("tool result expected")
    };
    assert_eq!(output.visible_text(), "chart: sales.png");
    assert_eq!(context.entries()[0].tool_images().to_vec(), vec![chart]);
}

#[test]
fn oversized_output_conversion_keeps_images() {
    let (mut transcript, run) = transcript();
    let chart = image("archive:chart", "image/png", 32);
    let payloads = transcript
        .append_with_policy(
            Entry::tool_result_with_images(
                EntryMeta::new(entry_id("tool"), None, run, 0),
                call_id("call"),
                "read",
                ToolOutput::Inline {
                    text: "x".repeat(DEFAULT_LARGE_OUTPUT_THRESHOLD + 1),
                },
                vec![chart.clone()],
                false,
            ),
            ToolOutputPolicy::default(),
        )
        .expect("append converts oversized text and keeps the image");
    assert_eq!(payloads.len(), 1);
    assert_eq!(payloads[0].0.as_str(), "entry:tool");
    assert_eq!(
        transcript.entries()[0].tool_images().to_vec(),
        vec![chart.clone()]
    );
    let context = build_model_context(&transcript, &entry_id("tool")).expect("context");
    let EntryKind::ToolResult { output, .. } = context.entries()[0].kind() else {
        panic!("tool result expected")
    };
    assert!(output.is_external());
    assert_eq!(context.entries()[0].tool_images().to_vec(), vec![chart]);
}

#[test]
fn image_ref_constructor_rejects_malformed_mime_types() {
    for mime_type in ["", "png", "image/", "/png", "image/png/extra", "image png"] {
        assert!(
            ImageRef::new(ident("archive:blob", OutputRef::new), mime_type, 1).is_err(),
            "mime type {mime_type:?} must be rejected"
        );
    }
    assert!(
        ImageRef::new(ident("archive:blob", OutputRef::new), "image/png", 0).is_ok(),
        "a well-formed mime type is accepted"
    );
}

#[test]
fn append_rejects_invalid_images_instead_of_dropping_them() {
    let (mut transcript, run) = transcript();
    let invalid: ImageRef = serde_json::from_str(
        r#"{"reference":"archive:broken","mime_type":"png","original_bytes":16}"#,
    )
    .expect("deserialization of stored JSON does not validate; append does");
    let result = transcript.append(Entry::new_with_images(
        EntryMeta::new(entry_id("invalid-image"), None, run.clone(), 0),
        EntryKind::tool_result(
            call_id("call"),
            "read",
            ToolOutput::Inline {
                text: "chart".to_owned(),
            },
            false,
        ),
        vec![invalid],
    ));
    assert!(matches!(result, Err(TranscriptError::InvalidImage { .. })));
    assert!(transcript.entries().is_empty());

    let result = transcript.append(Entry::new_with_images(
        EntryMeta::new(entry_id("images-on-text"), None, run, 0),
        EntryKind::UserMessage {
            text: "hello".to_owned(),
        },
        vec![image("archive:ok", "image/png", 4)],
    ));
    assert!(matches!(
        result,
        Err(TranscriptError::ImagesOnNonToolResult { .. })
    ));
    assert!(transcript.entries().is_empty());
}

#[test]
fn legacy_tool_result_json_without_images_loads_with_no_images() {
    let legacy = r#"{
        "runs": [{"id": "run", "status": "active"}],
        "entries": [{
            "meta": {"id": "tool", "run_id": "run", "sequence": 0},
            "kind": {
                "kind": "tool_result",
                "content": {
                    "call_id": "call",
                    "tool_name": "read",
                    "output": {"storage": "inline", "text": "ok"},
                    "failed": false
                }
            }
        }]
    }"#;
    let transcript: Transcript = serde_json::from_str(legacy).expect("old transcript loads");
    transcript.validate().expect("old transcript is valid");
    assert!(transcript.entries()[0].tool_images().is_empty());
    let context = build_model_context(&transcript, &entry_id("tool")).expect("context");
    assert!(context.entries()[0].tool_images().is_empty());
}

#[test]
fn entry_without_images_serializes_without_the_images_key() {
    let run = run_id("run");
    let without_images = Entry::new(
        EntryMeta::new(entry_id("plain"), None, run.clone(), 0),
        EntryKind::tool_result(
            call_id("call"),
            "read",
            ToolOutput::Inline {
                text: "ok".to_owned(),
            },
            false,
        ),
    );
    let value = serde_json::to_value(&without_images).expect("serialize Entry");
    assert!(
        value.get("images").is_none(),
        "an Entry with no images must not write an images key"
    );

    let chart = image("archive:chart", "image/png", 64);
    let with_images = Entry::tool_result_with_images(
        EntryMeta::new(entry_id("with"), None, run, 1),
        call_id("call"),
        "read",
        ToolOutput::Inline {
            text: "ok".to_owned(),
        },
        vec![chart.clone()],
        false,
    );
    let value = serde_json::to_value(&with_images).expect("serialize Entry");
    assert_eq!(
        value
            .get("images")
            .and_then(serde_json::Value::as_array)
            .map(Vec::len),
        Some(1)
    );
    let restored: Entry = serde_json::from_value(value).expect("deserialize Entry");
    assert_eq!(restored.tool_images().to_vec(), vec![chart]);
}

#[test]
fn estimate_counts_a_fixed_token_allowance_per_image() {
    let (mut plain_transcript, run) = transcript();
    append_read_result(
        &mut plain_transcript,
        &run,
        "result",
        None,
        "call",
        "ok",
        vec![],
    );
    let plain = estimate_context_tokens(
        &build_model_context(&plain_transcript, &entry_id("result")).expect("context"),
    );

    let (mut small_transcript, run) = transcript();
    append_read_result(
        &mut small_transcript,
        &run,
        "result",
        None,
        "call",
        "ok",
        vec![image("archive:small", "image/png", 8)],
    );
    let small = estimate_context_tokens(
        &build_model_context(&small_transcript, &entry_id("result")).expect("context"),
    );

    let (mut large_transcript, run) = transcript();
    append_read_result(
        &mut large_transcript,
        &run,
        "result",
        None,
        "call",
        "ok",
        vec![image("archive:large", "image/png", 8 * 1024 * 1024)],
    );
    let large = estimate_context_tokens(
        &build_model_context(&large_transcript, &entry_id("result")).expect("context"),
    );

    let (mut two_transcript, run) = transcript();
    append_read_result(
        &mut two_transcript,
        &run,
        "result",
        None,
        "call",
        "ok",
        vec![
            image("archive:a", "image/png", 8),
            image("archive:b", "image/png", 8),
        ],
    );
    let two = estimate_context_tokens(
        &build_model_context(&two_transcript, &entry_id("result")).expect("context"),
    );

    assert_eq!(
        small,
        plain + IMAGE_CONTEXT_TOKEN_ALLOWANCE,
        "one image adds the documented allowance"
    );
    assert_eq!(
        large, small,
        "the allowance does not depend on the image's size"
    );
    assert_eq!(two, plain + 2 * IMAGE_CONTEXT_TOKEN_ALLOWANCE);
}

#[test]
fn compaction_source_text_mentions_returned_images() {
    let (mut transcript, run) = transcript();
    append(
        &mut transcript,
        &run,
        "user",
        None,
        EntryKind::UserMessage {
            text: "look at the chart".to_owned(),
        },
    );
    append(
        &mut transcript,
        &run,
        "assistant",
        Some("user"),
        EntryKind::AssistantMessage {
            text: String::new(),
            reasoning: None,
            tool_calls: vec![ToolCall::new(
                call_id("call"),
                "read",
                r#"{"path":"chart.png"}"#,
            )],
        },
    );
    append_read_result(
        &mut transcript,
        &run,
        "result",
        Some("assistant"),
        "call",
        "chart.png",
        vec![image("archive:chart", "image/png", 2048)],
    );
    append(
        &mut transcript,
        &run,
        "tail",
        Some("result"),
        EntryKind::UserMessage {
            text: "thanks".to_owned(),
        },
    );
    let plan = plan_compaction(
        &transcript,
        &entry_id("tail"),
        &KeepSpec::new([entry_id("tail")], "keep the tail"),
    )
    .expect("plan");
    assert_eq!(
        plan.summarized_entries(),
        &[entry_id("user"), entry_id("assistant"), entry_id("result")]
    );
    let source = plan.request().source_text();
    assert!(
        source.contains("Tool result from read: chart.png"),
        "tool-result text stays visible to the summarizer: {source}"
    );
    assert!(
        source.contains("Image returned"),
        "the summarizer is told an image was returned: {source}"
    );
    assert!(
        source.contains("image/png"),
        "the summarizer is told the image's mime type: {source}"
    );
    assert!(
        source.contains("image content is not included"),
        "the summarizer is not led to believe it saw the image: {source}"
    );
}

#[test]
fn attention_answer_ids_are_typed_and_child_entries_are_supported() {
    let (mut transcript, run) = transcript();
    append(
        &mut transcript,
        &run,
        "spawn",
        None,
        EntryKind::ChildSpawned {
            child_id: conversation_id("child"),
            request: "work".to_owned(),
        },
    );
    append(
        &mut transcript,
        &run,
        "report",
        Some("spawn"),
        EntryKind::ChildReported {
            child_id: conversation_id("child"),
            report: "done".to_owned(),
        },
    );
    assert_eq!(transcript.entries().len(), 2);
}
