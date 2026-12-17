//! Shared test helpers: archive fixtures and small builders for `agent-core` values.

// Each integration test binary links this module and uses a different subset of the helpers.
#![allow(dead_code)]

use std::fs;
use std::path::PathBuf;

use agent_archive::Archive;
use agent_core::{
    ConversationId, Entry, EntryId, EntryKind, EntryMeta, OutputRef, Run, RunId, RunStatus,
    ToolCallId,
};
use tempfile::TempDir;

/// Opens a fresh archive in its own temporary directory.
pub fn archive() -> (TempDir, Archive) {
    let temp = TempDir::new().expect("temp dir");
    let archive = Archive::open(temp.path()).expect("open archive");
    (temp, archive)
}

/// Builds an identifier, failing the test on the (fixture-impossible) empty value.
pub fn ident<T>(value: &str, make: impl FnOnce(String) -> Result<T, agent_core::IdError>) -> T {
    make(value.to_owned()).expect("fixture identifiers are valid")
}

/// Builds a Conversation id.
pub fn conversation(value: &str) -> ConversationId {
    ident(value, ConversationId::new)
}

/// Builds an Entry id.
pub fn entry_id(value: &str) -> EntryId {
    ident(value, EntryId::new)
}

/// Builds a Run id.
pub fn run_id(value: &str) -> RunId {
    ident(value, RunId::new)
}

/// Builds a tool-call id.
pub fn call_id(value: &str) -> ToolCallId {
    ident(value, ToolCallId::new)
}

/// Builds an output reference.
pub fn output_ref(value: &str) -> OutputRef {
    ident(value, OutputRef::new)
}

/// Builds a user-message Entry with caller-supplied sequence and parent.
pub fn user_entry(run: &RunId, sequence: u64, id: &str, parent: Option<&str>, text: &str) -> Entry {
    Entry::new(
        EntryMeta::new(entry_id(id), parent.map(entry_id), run.clone(), sequence),
        EntryKind::UserMessage {
            text: text.to_owned(),
        },
    )
}

/// The conversations directory of an archive.
pub fn conversations_dir(archive: &Archive) -> PathBuf {
    archive.root().join("conversations")
}

/// Reads a Conversation log's lines; the caller names the encoded log file exactly.
pub fn read_lines(archive: &Archive, file_name: &str) -> Vec<String> {
    let bytes = fs::read(conversations_dir(archive).join(file_name)).expect("log file exists");
    let text = String::from_utf8(bytes).expect("log is UTF-8");
    text.lines().map(String::from).collect()
}

/// Appends one Run and `count` chained user Entries to a Conversation.
pub fn seed_conversation(archive: &Archive, conversation: &ConversationId, count: u64) -> RunId {
    let run = run_id("run");
    archive
        .append_run(
            conversation,
            &Run::new(run.clone(), RunStatus::Active, None),
        )
        .expect("run append");
    for sequence in 0..count {
        let parent = if sequence == 0 {
            None
        } else {
            Some(format!("e{}", sequence - 1))
        };
        archive
            .append_entry(
                conversation,
                &user_entry(
                    &run,
                    sequence,
                    &format!("e{sequence}"),
                    parent.as_deref(),
                    "text",
                ),
            )
            .expect("entry append");
    }
    run
}
