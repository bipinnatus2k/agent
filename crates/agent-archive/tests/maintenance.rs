//! Archive maintenance: zstd compression of idle logs, retention pruning and blob garbage
//! collection, plus transparent reads and rehydration of compressed logs.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use agent_archive::{Archive, ArchiveError, MaintenanceReport};
use agent_core::{
    Entry, EntryKind, EntryMeta, ImageRef, OutputRef, Run, RunId, RunStatus, ToolOutput,
};

mod common;

use common::{
    archive, call_id, conversation, conversations_dir, entry_id, output_ref, run_id,
    seed_conversation, user_entry,
};

/// The plaintext log path for a conversation whose id is file-name safe.
fn log_path(archive: &Archive, id: &str) -> PathBuf {
    conversations_dir(archive).join(format!("x{id}.jsonl"))
}

/// The compressed log path for a conversation whose id is file-name safe.
fn zst_path(archive: &Archive, id: &str) -> PathBuf {
    conversations_dir(archive).join(format!("x{id}.jsonl.zst"))
}

/// Sets a file's modification time so maintenance tests do not depend on wall-clock time.
fn set_mtime(path: &Path, time: SystemTime) {
    let file = fs::OpenOptions::new()
        .write(true)
        .open(path)
        .expect("open file for mtime");
    file.set_modified(time).expect("set modification time");
}

/// Builds a tool-result Entry with an external output reference.
fn external_entry(
    run: &RunId,
    sequence: u64,
    id: &str,
    parent: Option<&str>,
    reference: OutputRef,
) -> Entry {
    Entry::new(
        EntryMeta::new(entry_id(id), parent.map(entry_id), run.clone(), sequence),
        EntryKind::tool_result(
            call_id("call-external"),
            "build",
            ToolOutput::External {
                preview: "preview".to_owned(),
                reference,
                original_bytes: 100,
            },
            false,
        ),
    )
}

#[test]
fn idle_logs_are_compressed_and_reads_stay_equivalent() {
    let (_temp, archive) = archive();
    let id = conversation("idle");
    seed_conversation(&archive, &id, 3);
    let transcript_before = archive.load_transcript(&id).expect("load before");
    let entries_before = archive.entries_from(&id, 0).expect("entries before");
    let tail_before = archive.entries_from(&id, 1).expect("tail before");
    let last_before = archive.last_sequence(&id).expect("last before");
    assert_eq!(last_before, Some(2));

    let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000_000);
    let old = now - Duration::from_secs(10 * 24 * 3600);
    let plain = log_path(&archive, "idle");
    set_mtime(&plain, old);

    let report = archive
        .maintain(now, Duration::from_secs(3 * 24 * 3600), None)
        .expect("maintain");
    assert_eq!(
        report,
        MaintenanceReport {
            compressed: 1,
            pruned_logs: 0,
            pruned_blobs: 0,
        }
    );
    assert!(
        !plain.exists(),
        "plaintext log is removed after compression"
    );
    let compressed = zst_path(&archive, "idle");
    assert!(compressed.is_file(), "compressed log exists");
    assert_eq!(
        fs::metadata(&compressed)
            .expect("metadata")
            .modified()
            .expect("mtime"),
        old,
        "compressed log keeps the original modification time"
    );

    assert_eq!(
        archive.load_transcript(&id).expect("load after"),
        transcript_before
    );
    assert_eq!(
        archive.entries_from(&id, 0).expect("entries after"),
        entries_before
    );
    assert_eq!(
        archive.entries_from(&id, 1).expect("tail after"),
        tail_before
    );
    assert_eq!(archive.last_sequence(&id).expect("last after"), last_before);

    let second = archive
        .maintain(now, Duration::from_secs(3 * 24 * 3600), None)
        .expect("second maintain");
    assert_eq!(
        second,
        MaintenanceReport::default(),
        "a second pass is idempotent"
    );
    assert!(compressed.is_file());
    assert!(!plain.exists());
    assert_eq!(
        archive.load_transcript(&id).expect("load again"),
        transcript_before
    );
}

#[test]
fn appending_to_a_compressed_log_rehydrates_it() {
    let (_temp, archive) = archive();
    let id = conversation("rehydrate");
    let run = seed_conversation(&archive, &id, 2);
    let plain = log_path(&archive, "rehydrate");
    let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000_000);
    set_mtime(&plain, now - Duration::from_secs(10 * 24 * 3600));
    let report = archive
        .maintain(now, Duration::from_secs(86400), None)
        .expect("compress");
    assert_eq!(report.compressed, 1);
    assert!(!plain.exists());
    let compressed = zst_path(&archive, "rehydrate");
    assert!(compressed.is_file());

    archive
        .append_entry(&id, &user_entry(&run, 2, "e2", Some("e1"), "new"))
        .expect("append to compressed log");
    assert!(plain.is_file(), "plaintext log is restored");
    assert!(
        !compressed.exists(),
        "compressed log is removed after rehydration"
    );
    let entries = archive.entries_from(&id, 0).expect("entries");
    let sequences: Vec<u64> = entries
        .iter()
        .map(|entry| entry.meta().sequence())
        .collect();
    assert_eq!(sequences, vec![0, 1, 2]);
    assert_eq!(entries[0].meta().id(), &entry_id("e0"));
    assert_eq!(entries[2].meta().id(), &entry_id("e2"));
    assert!(matches!(
        entries[2].kind(),
        EntryKind::UserMessage { text } if text == "new"
    ));
    assert_eq!(archive.last_sequence(&id).expect("last"), Some(2));
    let transcript = archive.load_transcript(&id).expect("load");
    assert_eq!(transcript.entries().len(), 3);
    assert_eq!(transcript.runs().len(), 1);
}

#[test]
fn appending_a_run_to_a_compressed_log_rehydrates_it() {
    let (_temp, archive) = archive();
    let id = conversation("rehydrate-run");
    seed_conversation(&archive, &id, 1);
    let plain = log_path(&archive, "rehydrate-run");
    let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000_000);
    set_mtime(&plain, now - Duration::from_secs(10 * 24 * 3600));
    let report = archive
        .maintain(now, Duration::from_secs(86400), None)
        .expect("compress");
    assert_eq!(report.compressed, 1);
    let compressed = zst_path(&archive, "rehydrate-run");
    assert!(compressed.is_file());

    archive
        .append_run(&id, &Run::new(run_id("run2"), RunStatus::Active, None))
        .expect("append run to compressed log");
    assert!(plain.is_file());
    assert!(!compressed.exists());
    let transcript = archive.load_transcript(&id).expect("load");
    assert_eq!(transcript.runs().len(), 2);
    assert_eq!(transcript.entries().len(), 1);
}

#[test]
fn fresh_logs_are_not_compressed() {
    let (_temp, archive) = archive();
    let id = conversation("fresh");
    seed_conversation(&archive, &id, 1);
    let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000_000);
    let recent = now - Duration::from_secs(3600);
    let plain = log_path(&archive, "fresh");
    set_mtime(&plain, recent);

    let report = archive
        .maintain(now, Duration::from_secs(86400), None)
        .expect("maintain");
    assert_eq!(report, MaintenanceReport::default());
    assert!(plain.is_file());
    assert!(!zst_path(&archive, "fresh").exists());
    assert_eq!(archive.last_sequence(&id).expect("last"), Some(0));
}

#[test]
fn log_at_the_compression_cutoff_is_compressed() {
    let (_temp, archive) = archive();
    let id = conversation("cutoff");
    seed_conversation(&archive, &id, 1);
    let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000_000);
    let compress_after = Duration::from_secs(86400);
    let cutoff = now - compress_after;
    set_mtime(&log_path(&archive, "cutoff"), cutoff);

    let report = archive
        .maintain(now, compress_after, None)
        .expect("maintain");
    assert_eq!(report.compressed, 1);
    assert!(zst_path(&archive, "cutoff").is_file());
    assert!(!log_path(&archive, "cutoff").exists());
}

#[test]
fn retention_prunes_old_plaintext_and_compressed_logs() {
    let (_temp, archive) = archive();
    let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000_000);
    let old = now - Duration::from_secs(30 * 24 * 3600);
    let recent = now - Duration::from_secs(3600);

    // An already-compressed old conversation.
    let old_compressed = conversation("old-compressed");
    seed_conversation(&archive, &old_compressed, 1);
    set_mtime(&log_path(&archive, "old-compressed"), old);
    let first = archive
        .maintain(now, Duration::ZERO, None)
        .expect("compress old");
    assert_eq!(first.compressed, 1);
    assert!(zst_path(&archive, "old-compressed").is_file());

    // An old plaintext conversation and a recent one.
    let old_plain = conversation("old-plain");
    seed_conversation(&archive, &old_plain, 1);
    set_mtime(&log_path(&archive, "old-plain"), old);
    let recent_conv = conversation("recent");
    seed_conversation(&archive, &recent_conv, 1);
    set_mtime(&log_path(&archive, "recent"), recent);

    let report = archive
        .maintain(
            now,
            Duration::from_secs(86400),
            Some(Duration::from_secs(7 * 24 * 3600)),
        )
        .expect("prune");
    assert_eq!(report.pruned_logs, 2);
    assert_eq!(report.compressed, 0);
    assert_eq!(report.pruned_blobs, 0);
    assert!(!log_path(&archive, "old-plain").exists());
    assert!(!zst_path(&archive, "old-compressed").exists());
    assert!(log_path(&archive, "recent").is_file());
    assert!(!zst_path(&archive, "recent").exists());
    assert!(
        archive
            .load_transcript(&old_plain)
            .expect("pruned")
            .entries()
            .is_empty()
    );
    assert!(
        archive
            .load_transcript(&old_compressed)
            .expect("pruned")
            .entries()
            .is_empty()
    );
    assert_eq!(
        archive.entries_from(&recent_conv, 0).expect("recent").len(),
        1
    );
}

#[test]
fn compression_safely_replaces_a_stale_compressed_sibling() {
    let (_temp, archive) = archive();
    let id = conversation("stale");
    seed_conversation(&archive, &id, 2);
    let plain = log_path(&archive, "stale");
    let compressed = zst_path(&archive, "stale");
    fs::write(&compressed, b"stale garbage").expect("write stale compressed log");
    let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000_000);
    set_mtime(&plain, now - Duration::from_secs(10 * 24 * 3600));

    let report = archive
        .maintain(now, Duration::from_secs(86400), None)
        .expect("compress");
    assert_eq!(report.compressed, 1);
    assert!(!plain.exists());
    assert_eq!(
        archive.last_sequence(&id).expect("read compressed"),
        Some(1)
    );
    let transcript = archive.load_transcript(&id).expect("load compressed");
    assert_eq!(transcript.entries().len(), 2);
    assert_eq!(transcript.runs().len(), 1);
}

#[test]
fn blob_gc_removes_only_unreferenced_blobs() {
    let (_temp, archive) = archive();
    let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000_000);
    let old = now - Duration::from_secs(10 * 24 * 3600);

    // A compressed conversation references an external output blob.
    let compressed_conv = conversation("compressed-refs");
    let run_b = seed_conversation(&archive, &compressed_conv, 0);
    let compressed_ref = output_ref("sha256:compressed-output");
    archive
        .append_entry(
            &compressed_conv,
            &external_entry(&run_b, 0, "e0", None, compressed_ref.clone()),
        )
        .expect("append external");
    archive
        .store_blob(&compressed_ref, b"compressed output")
        .expect("store");
    set_mtime(&log_path(&archive, "compressed-refs"), old);
    let report = archive
        .maintain(now, Duration::ZERO, None)
        .expect("compress");
    assert_eq!(report.compressed, 1);
    assert!(zst_path(&archive, "compressed-refs").is_file());

    // A plaintext conversation references an external output blob and an image blob.
    let plain_conv = conversation("plain-refs");
    let run_a = seed_conversation(&archive, &plain_conv, 0);
    let external_ref = output_ref("sha256:external-output");
    let image_ref = output_ref("sha256:image");
    archive
        .append_entry(
            &plain_conv,
            &external_entry(&run_a, 0, "e0", None, external_ref.clone()),
        )
        .expect("append external");
    archive
        .append_entry(
            &plain_conv,
            &Entry::tool_result_with_images(
                EntryMeta::new(entry_id("img"), Some(entry_id("e0")), run_a.clone(), 1),
                call_id("call-img"),
                "screenshot",
                ToolOutput::Inline {
                    text: "captured".to_owned(),
                },
                vec![ImageRef::new(image_ref.clone(), "image/png", 12).expect("valid image")],
                false,
            ),
        )
        .expect("append image");
    archive
        .store_blob(&external_ref, b"external output")
        .expect("store");
    archive
        .store_blob(&image_ref, b"image bytes")
        .expect("store");
    let orphan_ref = output_ref("sha256:orphan");
    archive
        .store_blob(&orphan_ref, b"orphan bytes")
        .expect("store");
    set_mtime(
        &log_path(&archive, "plain-refs"),
        now - Duration::from_secs(3600),
    );

    let report = archive
        .maintain(now, Duration::from_secs(365 * 24 * 3600), None)
        .expect("gc");
    assert_eq!(report.pruned_blobs, 1, "only the orphan blob is removed");
    assert_eq!(report.compressed, 0);
    assert_eq!(report.pruned_logs, 0);
    assert_eq!(archive.load_blob(&orphan_ref).expect("orphan gone"), None);
    assert_eq!(
        archive.load_blob(&external_ref).expect("external kept"),
        Some(b"external output".to_vec())
    );
    assert_eq!(
        archive.load_blob(&image_ref).expect("image kept"),
        Some(b"image bytes".to_vec())
    );
    assert_eq!(
        archive.load_blob(&compressed_ref).expect("compressed kept"),
        Some(b"compressed output".to_vec())
    );
    let blob_count = fs::read_dir(archive.root().join("blobs"))
        .expect("blobs dir")
        .count();
    assert_eq!(blob_count, 3);
}

#[test]
fn blob_gc_is_skipped_when_a_log_is_corrupt() {
    let (_temp, archive) = archive();
    let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000_000);

    let good = conversation("good");
    let run = seed_conversation(&archive, &good, 0);
    let referenced = output_ref("sha256:referenced");
    archive
        .append_entry(
            &good,
            &external_entry(&run, 0, "e0", None, referenced.clone()),
        )
        .expect("append");
    archive
        .store_blob(&referenced, b"referenced")
        .expect("store");
    let orphan = output_ref("sha256:orphan");
    archive.store_blob(&orphan, b"orphan").expect("store");

    let corrupt = conversation("corrupt");
    seed_conversation(&archive, &corrupt, 2);
    let path = log_path(&archive, "corrupt");
    let mut lines: Vec<String> = fs::read_to_string(&path)
        .expect("log")
        .lines()
        .map(String::from)
        .collect();
    lines[1] = "this is not json".to_owned();
    fs::write(&path, lines.join("\n") + "\n").expect("rewrite");
    set_mtime(&path, now - Duration::from_secs(3600));
    set_mtime(&log_path(&archive, "good"), now - Duration::from_secs(3600));

    let error = archive
        .maintain(now, Duration::from_secs(365 * 24 * 3600), None)
        .expect_err("corrupt log must abort blob GC");
    assert!(
        matches!(error, ArchiveError::Corrupt { .. }),
        "unexpected error: {error:?}"
    );
    assert_eq!(
        archive.load_blob(&orphan).expect("orphan still present"),
        Some(b"orphan".to_vec())
    );
    assert_eq!(
        archive
            .load_blob(&referenced)
            .expect("referenced still present"),
        Some(b"referenced".to_vec())
    );
}

#[test]
fn blob_gc_is_skipped_when_a_compressed_log_is_unreadable() {
    let (_temp, archive) = archive();
    let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000_000);
    let id = conversation("broken-zst");
    seed_conversation(&archive, &id, 1);
    set_mtime(
        &log_path(&archive, "broken-zst"),
        now - Duration::from_secs(10 * 24 * 3600),
    );
    let report = archive
        .maintain(now, Duration::ZERO, None)
        .expect("compress");
    assert_eq!(report.compressed, 1);
    let compressed = zst_path(&archive, "broken-zst");
    fs::write(&compressed, b"not a zstd frame").expect("corrupt compressed log");
    let orphan = output_ref("sha256:orphan-zst");
    archive.store_blob(&orphan, b"orphan").expect("store");

    let error = archive
        .maintain(now, Duration::from_secs(365 * 24 * 3600), None)
        .expect_err("corrupt compressed log must abort blob GC");
    assert!(
        matches!(error, ArchiveError::Io { .. }),
        "unexpected error: {error:?}"
    );
    assert_eq!(
        archive.load_blob(&orphan).expect("orphan still present"),
        Some(b"orphan".to_vec())
    );
}
