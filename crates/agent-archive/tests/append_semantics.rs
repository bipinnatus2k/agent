//! Append semantics: idempotent replay, conflicting appends and sequence ordering.

use std::fs;

use agent_archive::ArchiveError;
use agent_core::{Entry, EntryKind, EntryMeta, Run, RunStatus};

mod common;

use common::{
    archive, conversation, conversations_dir, read_lines, run_id, seed_conversation, user_entry,
};

/// The encoded log file name for a conversation id consisting of safe characters.
fn log_name(id: &str) -> String {
    format!("x{id}.jsonl")
}

#[test]
fn replaying_the_same_entry_is_idempotent() {
    let (_temp, archive) = archive();
    let id = conversation("replay-entry");
    let run = run_id("run");
    seed_conversation(&archive, &id, 2);
    let replay = user_entry(&run, 1, "e1", Some("e0"), "text");
    archive.append_entry(&id, &replay).expect("replay is Ok");
    let lines = read_lines(&archive, &log_name("replay-entry"));
    assert_eq!(lines.len(), 3, "a replay must not gain a line");
    assert_eq!(archive.entries_from(&id, 0).expect("entries").len(), 2);
}

#[test]
fn replaying_the_same_run_is_idempotent() {
    let (_temp, archive) = archive();
    let id = conversation("replay-run");
    let run = run_id("run");
    archive
        .append_run(&id, &Run::new(run.clone(), RunStatus::Active, None))
        .expect("first append");
    archive
        .append_run(&id, &Run::new(run.clone(), RunStatus::Active, None))
        .expect("replay is Ok");
    let lines = read_lines(&archive, &log_name("replay-run"));
    assert_eq!(lines.len(), 1, "a replayed run must not gain a line");
}

#[test]
fn same_id_with_different_content_conflicts() {
    let (_temp, archive) = archive();
    let id = conversation("conflict-id");
    let run = run_id("run");
    seed_conversation(&archive, &id, 1);
    let conflicting = user_entry(&run, 0, "e0", None, "different text");
    let error = archive
        .append_entry(&id, &conflicting)
        .expect_err("same id, different content");
    assert!(matches!(
        error,
        ArchiveError::ConflictingAppend { line: 2, .. }
    ));
    // The log still loads and the conflicting content is absent.
    let entries = archive.entries_from(&id, 0).expect("log still loads");
    assert_eq!(entries.len(), 1);
    assert_eq!(
        entries[0].kind(),
        &EntryKind::UserMessage {
            text: "text".to_owned()
        }
    );
    assert_eq!(read_lines(&archive, &log_name("conflict-id")).len(), 2);
}

#[test]
fn same_sequence_with_different_content_conflicts() {
    let (_temp, archive) = archive();
    let id = conversation("conflict-seq");
    let run = run_id("run");
    seed_conversation(&archive, &id, 1);
    // A new id at an already-taken sequence is a conflict, not an out-of-order append.
    let conflicting = user_entry(&run, 0, "other", None, "other text");
    let error = archive
        .append_entry(&id, &conflicting)
        .expect_err("same sequence, different content");
    assert!(
        matches!(error, ArchiveError::ConflictingAppend { line: 2, .. }),
        "unexpected error: {error:?}"
    );
    assert_eq!(archive.entries_from(&id, 0).expect("load").len(), 1);
}

#[test]
fn new_entry_out_of_order_is_rejected() {
    let (_temp, archive) = archive();
    let id = conversation("out-of-order");
    let run = run_id("run");
    seed_conversation(&archive, &id, 1);
    // Skipping sequence 1 must fail with the expected-next value reported.
    let error = archive
        .append_entry(&id, &user_entry(&run, 2, "e2", Some("e0"), "text"))
        .expect_err("skipped sequence");
    assert!(matches!(
        error,
        ArchiveError::SequenceOutOfOrder {
            expected: 1,
            actual: 2,
            ..
        }
    ));
    // Rewinding below the next sequence with a fresh id conflicts too.
    let error = archive
        .append_entry(&id, &user_entry(&run, 0, "fresh", None, "text"))
        .expect_err("rewound sequence");
    assert!(matches!(error, ArchiveError::ConflictingAppend { .. }));
    assert_eq!(archive.last_sequence(&id).expect("last"), Some(0));
}

#[test]
fn first_entry_must_be_sequence_zero() {
    let (_temp, archive) = archive();
    let id = conversation("first-seq");
    let run = run_id("run");
    archive
        .append_run(&id, &Run::new(run.clone(), RunStatus::Active, None))
        .expect("run append");
    let error = archive
        .append_entry(&id, &user_entry(&run, 1, "e1", Some("e0"), "text"))
        .expect_err("first entry must be 0");
    assert!(matches!(
        error,
        ArchiveError::SequenceOutOfOrder {
            expected: 0,
            actual: 1,
            ..
        }
    ));
    assert_eq!(archive.last_sequence(&id).expect("empty"), None);
}

#[test]
fn run_id_conflict_with_different_content() {
    let (_temp, archive) = archive();
    let id = conversation("conflict-run");
    let run = run_id("run");
    archive
        .append_run(&id, &Run::new(run.clone(), RunStatus::Active, None))
        .expect("first append");
    let error = archive
        .append_run(&id, &Run::new(run.clone(), RunStatus::Completed, None))
        .expect_err("same run id, different status");
    assert!(matches!(
        error,
        ArchiveError::ConflictingAppend { line: 1, .. }
    ));
    let transcript = archive.load_transcript(&id).expect("load");
    assert_eq!(transcript.runs()[0].status(), RunStatus::Active);
}

#[test]
fn conflicting_entry_append_does_not_touch_the_file() {
    let (_temp, archive) = archive();
    let id = conversation("untouched");
    seed_conversation(&archive, &id, 2);
    let path = conversations_dir(&archive).join(log_name("untouched"));
    let before = fs::read(&path).expect("log exists");
    let run = run_id("run");
    let _ = archive.append_entry(
        &id,
        &Entry::new(
            EntryMeta::new(common::entry_id("e1"), Some(common::entry_id("e0")), run, 1),
            EntryKind::UserMessage {
                text: "changed".to_owned(),
            },
        ),
    );
    let after = fs::read(&path).expect("log exists");
    assert_eq!(before, after, "a failed append must not modify the log");
}
