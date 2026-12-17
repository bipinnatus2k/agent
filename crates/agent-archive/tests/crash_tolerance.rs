//! Crash tolerance: torn tails are ignored and repaired, corruption is reported precisely.

use std::fs;
use std::io::Write;

use agent_archive::{Archive, ArchiveError};

mod common;

use common::{archive, conversation, seed_conversation};

/// The encoded log file name for a conversation id consisting of safe characters.
fn log_name(id: &str) -> String {
    format!("x{id}.jsonl")
}

fn log_path(archive: &Archive, id: &str) -> std::path::PathBuf {
    archive.root().join("conversations").join(log_name(id))
}

#[test]
fn torn_tail_is_ignored_by_reads() {
    let (_temp, archive) = archive();
    let id = conversation("torn");
    seed_conversation(&archive, &id, 2);
    let path = log_path(&archive, "torn");
    // Simulate a crash mid-append: garbage bytes without a trailing newline.
    let mut file = fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .expect("open");
    file.write_all(b"{\"record\":\"entr").expect("torn write");
    drop(file);
    // Reads still serve every complete record before the torn tail.
    let entries = archive.entries_from(&id, 0).expect("torn tail ignored");
    assert_eq!(entries.len(), 2);
    let transcript = archive.load_transcript(&id).expect("torn tail ignored");
    assert_eq!(transcript.entries().len(), 2);
    assert_eq!(archive.last_sequence(&id).expect("last"), Some(1));
}

#[test]
fn next_append_truncates_the_torn_tail() {
    let (_temp, archive) = archive();
    let id = conversation("repair");
    let run = run_fixture();
    seed_conversation(&archive, &id, 1);
    let path = log_path(&archive, "repair");
    let mut file = fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .expect("open");
    file.write_all(b"{\"record\":\"entry\",\"entry\":{\"meta\"")
        .expect("torn write");
    drop(file);
    // The next append succeeds and repairs the file back to valid JSONL.
    archive
        .append_entry(&id, &next_entry(&run, 1, "e1", Some("e0")))
        .expect("append after torn tail");
    let content = fs::read_to_string(&path).expect("log");
    assert_eq!(content.lines().count(), 3, "torn tail must be truncated");
    assert!(content.ends_with('\n'), "log must end with a newline");
    let transcript = archive.load_transcript(&id).expect("load");
    assert_eq!(transcript.entries().len(), 2);
    assert_eq!(transcript.entries()[1].meta().sequence(), 1);
}

#[test]
fn unparsable_last_complete_line_is_ignored_like_a_torn_tail() {
    let (_temp, archive) = archive();
    let id = conversation("torn-complete");
    seed_conversation(&archive, &id, 1);
    let path = log_path(&archive, "torn-complete");
    // A complete line (trailing newline) whose JSON was cut short by a crash and padding.
    fs::write(&path, {
        let mut lines = fs::read_to_string(&path).expect("log").into_bytes();
        lines.extend_from_slice(b"{not json at all\n");
        lines
    })
    .expect("append broken last line");
    let entries = archive.entries_from(&id, 0).expect("reads skip it");
    assert_eq!(entries.len(), 1);
    // An append after it repairs the file: the broken line is dropped.
    let run = run_fixture();
    archive
        .append_entry(&id, &next_entry(&run, 1, "e1", Some("e0")))
        .expect("append repairs");
    let transcript = archive.load_transcript(&id).expect("load");
    assert_eq!(transcript.entries().len(), 2);
    assert_eq!(fs::read_to_string(&path).expect("log").lines().count(), 3);
}

#[test]
fn corrupt_middle_line_is_reported_with_its_line_number() {
    let (_temp, archive) = archive();
    let id = conversation("corrupt");
    seed_conversation(&archive, &id, 3);
    let path = log_path(&archive, "corrupt");
    let mut lines: Vec<String> = fs::read_to_string(&path)
        .expect("log")
        .lines()
        .map(String::from)
        .collect();
    lines[1] = "this is not json".to_owned();
    fs::write(&path, lines.join("\n") + "\n").expect("rewrite");
    let error = archive.entries_from(&id, 0).expect_err("corrupt line 2");
    match error {
        ArchiveError::Corrupt { line, .. } => assert_eq!(line, 2),
        other => panic!("expected Corrupt, got {other:?}"),
    }
    // The whole-log read reports the same line number.
    match archive.load_transcript(&id).expect_err("corrupt") {
        ArchiveError::Corrupt { line, .. } => assert_eq!(line, 2),
        other => panic!("expected Corrupt, got {other:?}"),
    }
}

#[test]
fn corrupt_line_in_the_middle_of_a_long_log_is_found_by_the_tail_scan() {
    let (_temp, archive) = archive();
    let id = conversation("corrupt-deep");
    seed_conversation(&archive, &id, 3);
    let path = log_path(&archive, "corrupt-deep");
    let mut lines: Vec<String> = fs::read_to_string(&path)
        .expect("log")
        .lines()
        .map(String::from)
        .collect();
    lines[1] = "{\"record\":\"entry\"".to_owned(); // complete line, invalid JSON
    fs::write(&path, lines.join("\n") + "\n").expect("rewrite");
    match archive.entries_from(&id, 0).expect_err("corrupt line 2") {
        ArchiveError::Corrupt { line, .. } => assert_eq!(line, 2),
        other => panic!("expected Corrupt, got {other:?}"),
    }
}

#[test]
fn duplicate_entry_sequence_is_corruption() {
    let (_temp, archive) = archive();
    let id = conversation("dup-seq");
    seed_conversation(&archive, &id, 3);
    let path = log_path(&archive, "dup-seq");
    let mut lines: Vec<String> = fs::read_to_string(&path)
        .expect("log")
        .lines()
        .map(String::from)
        .collect();
    // Make line 3 (sequence 1) carry sequence 0 again: a repeat of a different record.
    lines[2] = lines[2].replace("\"sequence\":1", "\"sequence\":0");
    fs::write(&path, lines.join("\n") + "\n").expect("rewrite");
    match archive.load_transcript(&id).expect_err("gap/repeat") {
        ArchiveError::Corrupt { line, .. } => assert_eq!(line, 3),
        other => panic!("expected Corrupt, got {other:?}"),
    }
}

#[test]
fn entry_sequence_gap_is_corruption() {
    let (_temp, archive) = archive();
    let id = conversation("gap");
    seed_conversation(&archive, &id, 3);
    let path = log_path(&archive, "gap");
    let mut lines: Vec<String> = fs::read_to_string(&path)
        .expect("log")
        .lines()
        .map(String::from)
        .collect();
    lines[2] = lines[2].replace("\"sequence\":1", "\"sequence\":5");
    fs::write(&path, lines.join("\n") + "\n").expect("rewrite");
    match archive.entries_from(&id, 0).expect_err("gap") {
        ArchiveError::Corrupt { line, .. } => assert_eq!(line, 3),
        other => panic!("expected Corrupt, got {other:?}"),
    }
}

#[test]
fn entry_with_unknown_run_is_corrupt_naming_the_entry_line() {
    let (_temp, archive) = archive();
    let id = conversation("orphan-entry");
    seed_conversation(&archive, &id, 2);
    let path = log_path(&archive, "orphan-entry");
    let mut lines: Vec<String> = fs::read_to_string(&path)
        .expect("log")
        .lines()
        .map(String::from)
        .collect();
    // Point the second entry's run at a run the log does not record.
    lines[2] = lines[2].replace("\"run_id\":\"run\"", "\"run_id\":\"ghost\"");
    fs::write(&path, lines.join("\n") + "\n").expect("rewrite");
    match archive.load_transcript(&id).expect_err("unknown run") {
        ArchiveError::Corrupt { line, .. } => assert_eq!(line, 3, "the entry's line"),
        other => panic!("expected Corrupt, got {other:?}"),
    }
}

#[test]
fn run_recorded_after_its_entries_is_accepted() {
    // Runs may be recorded after the entries that refer to them; the check runs after the
    // whole log has been read, so this ordering is valid.
    let (_temp, archive) = archive();
    let id = conversation("late-run");
    let run = run_fixture();
    // Append the entry first (the log does not hold the run yet): the append path does not
    // forbid this, and load resolves the reference once the run line exists.
    let entry = next_entry(&run, 0, "e0", None);
    let _ = archive.append_entry(&id, &entry);
    archive
        .append_run(
            &id,
            &agent_core::Run::new(run.clone(), agent_core::RunStatus::Active, None),
        )
        .expect("late run append");
    let transcript = archive.load_transcript(&id).expect("load");
    assert_eq!(transcript.entries().len(), 1);
    assert_eq!(transcript.runs().len(), 1);
}

/// A run id shared by the fixture builders in this file.
fn run_fixture() -> agent_core::RunId {
    common::run_id("run")
}

/// Builds the next chained user entry for the fixtures above.
fn next_entry(
    run: &agent_core::RunId,
    sequence: u64,
    id: &str,
    parent: Option<&str>,
) -> agent_core::Entry {
    common::user_entry(run, sequence, id, parent, "text")
}
