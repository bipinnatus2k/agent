//! The JSONL record envelope stored in a Conversation log.
//!
//! `Entry` and `Run` keep their exact `agent-core` serde representation; the envelope only adds a
//! `record` tag that says which one a line contains. Unknown tags deserialize into
//! [`LogRecord::Unknown`] and are skipped by readers, so newer record kinds remain forward
//! compatible.

use agent_core::{Entry, Run};
use serde::{Deserialize, Serialize};

/// A record parsed from a Conversation log line.
#[derive(Debug, Deserialize)]
#[serde(tag = "record", rename_all = "snake_case")]
pub(crate) enum LogRecord {
    /// A Run record.
    Run {
        /// The stored Run.
        run: Run,
    },
    /// An Entry record.
    Entry {
        /// The stored Entry.
        entry: Entry,
    },
    /// A record kind this version does not understand; skipped on load.
    #[serde(other)]
    Unknown,
}

/// Borrowed form used to serialize a record with the same envelope as [`LogRecord`].
#[derive(Debug, Serialize)]
#[serde(tag = "record", rename_all = "snake_case")]
pub(crate) enum RecordRef<'a> {
    /// A Run record.
    Run {
        /// The Run to serialize.
        run: &'a Run,
    },
    /// An Entry record.
    Entry {
        /// The Entry to serialize.
        entry: &'a Entry,
    },
}

/// Serializes a Run record to its canonical compact JSON line, without a newline.
pub(crate) fn serialize_run(run: &Run) -> Result<String, serde_json::Error> {
    serde_json::to_string(&RecordRef::Run { run })
}

/// Serializes an Entry record to its canonical compact JSON line, without a newline.
pub(crate) fn serialize_entry(entry: &Entry) -> Result<String, serde_json::Error> {
    serde_json::to_string(&RecordRef::Entry { entry })
}

/// Returns whether `record` serializes to exactly `line`.
///
/// Equality is by the serialized record, so a replay with the same exact content is recognized
/// and any difference is a conflict.
pub(crate) fn matches_line(record: &LogRecord, line: &str) -> bool {
    let serialized = match record {
        LogRecord::Run { run } => serialize_run(run),
        LogRecord::Entry { entry } => serialize_entry(entry),
        LogRecord::Unknown => return false,
    };
    match serialized {
        Ok(serialized) => serialized == line,
        Err(_) => false,
    }
}
