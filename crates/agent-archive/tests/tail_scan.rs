//! The backwards tail scan: `entries_from` and `last_sequence`.

mod common;

use common::{archive, conversation, seed_conversation, user_entry};

#[test]
fn entries_from_zero_returns_all() {
    let (_temp, archive) = archive();
    let id = conversation("tail-all");
    seed_conversation(&archive, &id, 5);
    let entries = archive.entries_from(&id, 0).expect("all");
    assert_eq!(entries.len(), 5);
    for (index, entry) in entries.iter().enumerate() {
        assert_eq!(entry.meta().sequence(), index as u64, "ascending order");
    }
}

#[test]
fn entries_from_middle_returns_the_suffix() {
    let (_temp, archive) = archive();
    let id = conversation("tail-mid");
    seed_conversation(&archive, &id, 6);
    let entries = archive.entries_from(&id, 3).expect("from 3");
    let sequences: Vec<u64> = entries
        .iter()
        .map(|entry| entry.meta().sequence())
        .collect();
    assert_eq!(sequences, vec![3, 4, 5]);
}

#[test]
fn entries_from_last_returns_one() {
    let (_temp, archive) = archive();
    let id = conversation("tail-last");
    seed_conversation(&archive, &id, 4);
    let entries = archive.entries_from(&id, 3).expect("from 3");
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].meta().sequence(), 3);
}

#[test]
fn entries_from_beyond_the_end_is_empty() {
    let (_temp, archive) = archive();
    let id = conversation("tail-beyond");
    seed_conversation(&archive, &id, 3);
    assert!(archive.entries_from(&id, 3).expect("beyond").is_empty());
    assert!(
        archive
            .entries_from(&id, 1000)
            .expect("far beyond")
            .is_empty()
    );
}

#[test]
fn entries_from_crosses_chunk_boundaries_without_loss() {
    // 5,000 small entries: the log spans several 64 KiB chunks, so lines that straddle a
    // chunk boundary must still be found by the backwards scan.
    let (_temp, archive) = archive();
    let id = conversation("tail-5000");
    seed_conversation(&archive, &id, 5_000);
    let entries = archive.entries_from(&id, 4_990).expect("tail of 5000");
    let sequences: Vec<u64> = entries
        .iter()
        .map(|entry| entry.meta().sequence())
        .collect();
    assert_eq!(sequences, (4_990..=4_999).collect::<Vec<u64>>());
    // And the full range still works through the same path.
    let all = archive.entries_from(&id, 0).expect("all of 5000");
    assert_eq!(all.len(), 5_000);
    assert_eq!(all[0].meta().sequence(), 0);
    assert_eq!(all[4_999].meta().sequence(), 4_999);
}

#[test]
fn last_sequence_reports_the_last_entry() {
    let (_temp, archive) = archive();
    let id = conversation("tail-seq");
    seed_conversation(&archive, &id, 7);
    assert_eq!(archive.last_sequence(&id).expect("last"), Some(6));
}

#[test]
fn last_sequence_works_on_a_long_log() {
    let (_temp, archive) = archive();
    let id = conversation("tail-seq-5000");
    seed_conversation(&archive, &id, 5_000);
    assert_eq!(archive.last_sequence(&id).expect("last"), Some(4_999));
}

#[test]
fn runs_only_log_has_no_last_sequence() {
    let (_temp, archive) = archive();
    let id = conversation("tail-runs-only");
    let run = common::run_id("run");
    archive
        .append_run(
            &id,
            &agent_core::Run::new(run, agent_core::RunStatus::Active, None),
        )
        .expect("run append");
    assert_eq!(archive.last_sequence(&id).expect("no entries"), None);
    assert!(archive.entries_from(&id, 0).expect("no entries").is_empty());
}

#[test]
fn entries_from_ignores_a_torn_tail() {
    let (_temp, archive) = archive();
    let id = conversation("tail-torn");
    seed_conversation(&archive, &id, 4);
    let path = archive
        .root()
        .join("conversations")
        .join("xtail-torn.jsonl");
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .expect("open log");
    std::io::Write::write_all(&mut file, b"{\"record\":\"entry\",\"entry\":{\"met")
        .expect("torn write");
    let entries = archive.entries_from(&id, 2).expect("torn ignored");
    let sequences: Vec<u64> = entries
        .iter()
        .map(|entry| entry.meta().sequence())
        .collect();
    assert_eq!(sequences, vec![2, 3]);
}

#[test]
fn a_long_torn_line_across_chunks_is_ignored() {
    // A torn tail longer than one 64 KiB chunk: the backwards scan must drop all of it.
    let (_temp, archive) = archive();
    let id = conversation("tail-huge-torn");
    seed_conversation(&archive, &id, 2);
    let path = archive
        .root()
        .join("conversations")
        .join("xtail-huge-torn.jsonl");
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .expect("open log");
    let garbage = "x".repeat(3 * 64 * 1024);
    std::io::Write::write_all(&mut file, garbage.as_bytes()).expect("torn write");
    let entries = archive.entries_from(&id, 0).expect("torn ignored");
    assert_eq!(entries.len(), 2);
    // The next append repairs the file to just its two valid lines.
    archive
        .append_entry(
            &id,
            &user_entry(&common::run_id("run"), 2, "e2", Some("e1"), "text"),
        )
        .expect("append after huge torn tail");
    let content = std::fs::read_to_string(&path).expect("log");
    assert_eq!(content.lines().count(), 3 + 1, "run + e0 + e1 + e2");
}

#[test]
fn appending_thousands_of_entries_is_not_quadratic() {
    // The fresh-append path must scan only the log's tail, not the whole file: appending N
    // entries is then O(N), while a full-file read per append makes it O(N^2). 4,000 entries
    // stay far under a generous 20-second debug budget (~2 s measured); a reintroduced
    // whole-file scan per append costs over a minute in debug and fails this test.
    use std::time::{Duration, Instant};
    let (_temp, archive) = archive();
    let id = conversation("tail-throughput");
    let run = common::run_id("run");
    archive
        .append_run(
            &id,
            &agent_core::Run::new(run.clone(), agent_core::RunStatus::Active, None),
        )
        .expect("run append");
    let start = Instant::now();
    for sequence in 0..4_000u64 {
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
                    "text",
                ),
            )
            .expect("append");
    }
    let elapsed = start.elapsed();
    assert!(
        elapsed < Duration::from_secs(20),
        "4,000 appends took {elapsed:?}; a full-file scan per append would exceed this"
    );
    // Sanity: the log is complete and readable through the same tail paths.
    assert_eq!(archive.last_sequence(&id).expect("last"), Some(3_999));
    assert_eq!(archive.entries_from(&id, 3_990).expect("tail").len(), 10);
}
