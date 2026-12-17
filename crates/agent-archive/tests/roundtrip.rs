//! Round-trip, empty-archive and Transcript assembly tests through the public API.

use std::fs;

use agent_core::{Entry, EntryKind, EntryMeta, ImageRef, Run, RunStatus, ToolOutput, Transcript};

mod common;

use common::{
    archive, call_id, conversation, entry_id, output_ref, run_id, seed_conversation, user_entry,
};

#[test]
fn empty_archive_reads_as_empty() {
    let (_temp, archive) = archive();
    let id = conversation("me/scout");
    let transcript = archive.load_transcript(&id).expect("absent log");
    assert!(transcript.entries().is_empty());
    assert!(transcript.runs().is_empty());
    assert_eq!(transcript, Transcript::new());
    assert!(archive.entries_from(&id, 0).expect("absent log").is_empty());
    assert_eq!(archive.last_sequence(&id).expect("absent log"), None);
}

#[test]
fn runs_and_entries_round_trip_in_order() {
    let (_temp, archive) = archive();
    let id = conversation("me/scout");
    let run = run_id("run");
    archive
        .append_run(&id, &Run::new(run.clone(), RunStatus::Active, None))
        .expect("run append");
    for sequence in 0..3_u64 {
        let parent = if sequence == 0 {
            None
        } else {
            Some(format!("e{}", sequence - 1))
        };
        archive
            .append_entry(
                &id,
                &user_entry(
                    &run,
                    sequence,
                    &format!("e{sequence}"),
                    parent.as_deref(),
                    if sequence == 0 { "first" } else { "text" },
                ),
            )
            .expect("entry append");
    }
    let transcript = archive.load_transcript(&id).expect("load");
    assert_eq!(transcript.runs().len(), 1);
    assert_eq!(transcript.runs()[0].id(), &run);
    assert_eq!(transcript.runs()[0].status(), RunStatus::Active);
    assert_eq!(transcript.entries().len(), 3);
    for (index, entry) in transcript.entries().iter().enumerate() {
        assert_eq!(entry.meta().sequence(), index as u64);
    }
    assert_eq!(
        transcript.entries()[0].kind(),
        &EntryKind::UserMessage {
            text: "first".to_owned()
        }
    );
    assert_eq!(
        transcript.entries()[1].meta().parent_id(),
        Some(&entry_id("e0"))
    );
}

#[test]
fn entry_with_images_round_trips_exactly() {
    let (_temp, archive) = archive();
    let id = conversation("images");
    let run = run_id("run");
    archive
        .append_run(&id, &Run::new(run.clone(), RunStatus::Active, None))
        .expect("run append");
    let reference = output_ref("sha256:abc123");
    let entry = Entry::tool_result_with_images(
        EntryMeta::new(entry_id("shot"), None, run.clone(), 0),
        call_id("call-1"),
        "screenshot",
        ToolOutput::Inline {
            text: "captured".to_owned(),
        },
        vec![ImageRef::new(reference.clone(), "image/png", 42).expect("valid image")],
        false,
    );
    archive.append_entry(&id, &entry).expect("append");
    let transcript = archive.load_transcript(&id).expect("load");
    assert_eq!(transcript.entries().len(), 1);
    assert_eq!(transcript.entries()[0], entry);
    assert_eq!(transcript.entries()[0].tool_images().len(), 1);
    assert_eq!(
        transcript.entries()[0].tool_images()[0].reference(),
        &reference
    );
}

#[test]
fn entry_with_external_output_round_trips_exactly() {
    let (_temp, archive) = archive();
    let id = conversation("external");
    let run = run_id("run");
    archive
        .append_run(&id, &Run::new(run.clone(), RunStatus::Active, None))
        .expect("run append");
    let entry = Entry::new(
        EntryMeta::new(entry_id("tool"), None, run.clone(), 0),
        EntryKind::tool_result(
            call_id("call-1"),
            "build",
            ToolOutput::External {
                preview: "truncated".to_owned(),
                reference: output_ref("sha256:deadbeef"),
                original_bytes: 10_000,
            },
            false,
        ),
    );
    archive.append_entry(&id, &entry).expect("append");
    let transcript = archive.load_transcript(&id).expect("load");
    assert_eq!(transcript.entries(), std::slice::from_ref(&entry));
    assert!(matches!(
        transcript.entries()[0].kind(),
        EntryKind::ToolResult {
            output: ToolOutput::External { .. },
            ..
        }
    ));
}

#[test]
fn conversations_do_not_share_log_lines() {
    let (_temp, archive) = archive();
    let first = conversation("me/scout");
    let second = conversation("me/other");
    seed_conversation(&archive, &first, 2);
    seed_conversation(&archive, &second, 1);
    assert_eq!(archive.entries_from(&first, 0).expect("first").len(), 2);
    assert_eq!(archive.entries_from(&second, 0).expect("second").len(), 1);
    assert_eq!(
        fs::read_dir(archive.root().join("conversations"))
            .expect("dir")
            .count(),
        2
    );
}

#[test]
fn unknown_record_lines_are_skipped_on_load() {
    let (_temp, archive) = archive();
    let id = conversation("future");
    seed_conversation(&archive, &id, 1);
    let log = archive.root().join("conversations").join("xfuture.jsonl");
    let lines: Vec<String> = fs::read_to_string(&log)
        .expect("log")
        .lines()
        .map(String::from)
        .collect();
    // Insert an unknown record kind in the middle, as a newer writer would.
    let mut with_unknown = vec![lines[0].clone()];
    with_unknown.push(r#"{"record":"quantum","payload":{"x":1}}"#.to_owned());
    with_unknown.push(lines[1].clone());
    fs::write(&log, with_unknown.join("\n") + "\n").expect("rewrite log");
    let transcript = archive.load_transcript(&id).expect("load");
    assert_eq!(transcript.entries().len(), 1);
    assert_eq!(transcript.entries()[0].meta().sequence(), 0);
    assert_eq!(archive.last_sequence(&id).expect("last"), Some(0));
    assert_eq!(archive.entries_from(&id, 0).expect("tail read").len(), 1);
}
