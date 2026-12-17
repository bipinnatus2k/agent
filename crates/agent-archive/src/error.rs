//! The error type returned by every archive operation.

use std::io;
use std::path::PathBuf;

use agent_core::OutputRef;
use thiserror::Error;

/// An error raised by the archive while opening, reading, appending or storing data.
#[derive(Debug, Error)]
pub enum ArchiveError {
    /// A file-system operation failed.
    #[error("archive I/O error at `{path}`: {source}")]
    Io {
        /// The path that was being accessed.
        path: PathBuf,
        /// The underlying I/O error.
        #[source]
        source: io::Error,
    },
    /// A log file contains a corrupt or invalid complete line.
    #[error("corrupt archive log `{path}` at line {line}: {reason}")]
    Corrupt {
        /// The log file path.
        path: PathBuf,
        /// The one-based line number of the offending line.
        line: usize,
        /// What was wrong with the line or its record.
        reason: String,
    },
    /// An append disagrees with a record already stored in the log.
    #[error("conflicting append to `{path}` at line {line}: {reason}")]
    ConflictingAppend {
        /// The log file path.
        path: PathBuf,
        /// The one-based line number of the existing conflicting record.
        line: usize,
        /// What conflicted.
        reason: String,
    },
    /// An appended Entry sequence does not immediately follow the previous sequence.
    #[error("entry sequence {actual} is out of order for `{path}`: expected {expected}")]
    SequenceOutOfOrder {
        /// The log file path.
        path: PathBuf,
        /// The sequence the log expected next.
        expected: u64,
        /// The sequence supplied by the caller.
        actual: u64,
    },
    /// A blob reference already holds different bytes.
    #[error("blob `{reference}` at `{path}` already exists with different bytes")]
    BlobConflict {
        /// The reference that already names different bytes.
        reference: OutputRef,
        /// The existing blob file path.
        path: PathBuf,
    },
    /// A record could not be serialized to its JSONL form.
    #[error("failed to serialize an archive record for `{path}`: {source}")]
    Serialize {
        /// The log file path.
        path: PathBuf,
        /// The serialization error.
        #[source]
        source: serde_json::Error,
    },
    /// Stored records could not be assembled into an `agent-core` Transcript.
    #[error("failed to reconstruct the Transcript for `{path}`: {source}")]
    Transcript {
        /// The log file path.
        path: PathBuf,
        /// The deserialization error.
        #[source]
        source: serde_json::Error,
    },
    /// An identifier or reference could not be constructed from its value.
    #[error("invalid identifier or reference `{value}`: {source}")]
    InvalidReference {
        /// The rejected value.
        value: String,
        /// The reason the value was rejected.
        #[source]
        source: agent_core::IdError,
    },
}
