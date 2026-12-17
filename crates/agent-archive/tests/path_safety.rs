//! Id-to-file-name mapping: hostile ids stay inside the archive and round-trip.

use std::path::Path;

mod common;

use common::{archive, conversation, seed_conversation};

/// The conversation ids the brief requires, each getting its own log file.
const IDS: [&str; 8] = [
    "me/scout",
    "a b",
    "..",
    ".",
    "CON",
    "a:b",
    "路径/é",
    "../../x",
];

#[test]
fn every_hostile_id_gets_its_own_log_inside_the_root() {
    let (_temp, archive) = archive();
    let root = archive.root().canonicalize().expect("root exists");
    for raw in IDS {
        let id = conversation(raw);
        seed_conversation(&archive, &id, 1);
        let transcript = archive.load_transcript(&id).expect("round trip");
        assert_eq!(transcript.entries().len(), 1, "id {raw:?} round-trips");
        assert_eq!(transcript.entries()[0].meta().sequence(), 0);
    }
    // Each id produced its own distinct log file.
    let logs: Vec<_> = std::fs::read_dir(archive.root().join("conversations"))
        .expect("dir")
        .map(|entry| {
            entry
                .expect("entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    assert_eq!(logs.len(), IDS.len(), "one file per id: {logs:?}");
    // Every log file stays inside the archive root.
    for file in logs {
        let path = archive
            .root()
            .join("conversations")
            .join(&file)
            .canonicalize()
            .expect("file exists");
        assert!(path.starts_with(&root), "{file} escaped the archive root");
    }
}

#[test]
fn traversal_id_does_not_escape_the_conversations_dir() {
    let (_temp, archive) = archive();
    let id = conversation("../../x");
    seed_conversation(&archive, &id, 1);
    let log = archive
        .root()
        .join("conversations")
        .join("x%2E%2E%2F%2E%2E%2Fx.jsonl");
    assert!(log.is_file(), "expected the encoded file {log:?} to exist");
    assert_eq!(
        archive.entries_from(&id, 0).expect("entries").len(),
        1,
        "the traversal id still round-trips through its encoded file"
    );
    // Nothing was written outside the archive root.
    let parent = archive.root().parent().expect("root has a parent");
    assert!(!parent.join("x.jsonl").exists());
}

#[test]
fn distinct_ids_never_share_a_log_file() {
    let (_temp, archive) = archive();
    // `a/b` and `a%2Fb` differ only after decoding; the encoding must keep them apart.
    let first = conversation("a/b");
    let second = conversation("a%2Fb");
    seed_conversation(&archive, &first, 1);
    seed_conversation(&archive, &second, 2);
    assert_eq!(archive.entries_from(&first, 0).expect("first").len(), 1);
    assert_eq!(archive.entries_from(&second, 0).expect("second").len(), 2);
}

#[test]
fn root_reports_the_directory_it_was_opened_with() {
    let (temp, archive) = archive();
    let expected = temp.path();
    assert!(
        same_path(archive.root(), expected),
        "root {:?} != {:?}",
        archive.root(),
        expected
    );
}

fn same_path(left: &Path, right: &Path) -> bool {
    left == right
}
