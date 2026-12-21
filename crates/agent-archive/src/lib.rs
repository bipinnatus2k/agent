//! Durable, append-only storage for Conversation Transcripts outside Restate.
//!
//! The decided rules for this archive are (ADR-0003):
//!
//! * A Conversation's full **Transcript** lives here, outside Restate. Restate keeps only bounded
//!   working state and calls this crate for durable reads and writes.
//! * The Transcript is **append-only**: Entries and Runs are appended and never edited or deleted.
//!   Retention is forever by default; [`Archive::maintain`] can compress idle logs, delete logs
//!   past an explicitly configured retention period, and garbage-collect unreferenced blobs.
//! * Each Conversation has **one JSONL log** under `conversations/`. Entries are written once and
//!   read sequentially or from the tail, so one JSON record per line is the natural format. A
//!   [`Run`](agent_core::Run) and an [`Entry`](agent_core::Entry) are stored through their
//!   `agent-core` serde representation inside a small envelope that distinguishes the two.
//! * Idle logs may be compressed with zstd to `x<encoded-conversation-id>.jsonl.zst`. Reads treat
//!   a compressed-only log as its decoded plaintext; an append first rehydrates it to a
//!   plaintext log.
//! * Large payloads never go inside the Transcript. A large tool output or an image is carried by
//!   an [`OutputRef`](agent_core::OutputRef) (inside [`ToolOutput::External`](agent_core::ToolOutput)
//!   or [`ImageRef`](agent_core::ImageRef)), while the bytes live under `blobs/` keyed by that
//!   reference. The runtime stores the bytes first and then records the reference.
//!
//! # File layout
//!
//! ```text
//! <root>/
//!   conversations/
//!     x<encoded-conversation-id>.jsonl
//!     x<encoded-conversation-id>.jsonl.zst
//!   blobs/
//!     x<encoded-output-ref>.blob
//! ```
//!
//! Ids and references may contain any character (`/`, `:`, spaces, Unicode, `..`, Windows device
//! names). They are encoded into a single safe file-name component by [`naming`]: a leading `x`,
//! lowercase ASCII alphanumerics, `_` and `-` kept literally, and every other UTF-8 byte written
//! as `%XX` with uppercase hex digits. The encoding is injective, reversible, free of path
//! separators, and injective even on case-insensitive file systems, so no id or reference can
//! escape its directory or share a file with another value.
//!
//! # Records, replay and crashes
//!
//! Each log line is a JSON object with a `record` tag, either `{"record":"entry","entry":{…}}`
//! or `{"record":"run","run":{…}}`. Unknown record kinds are skipped on read so a newer writer
//! can append record kinds an older reader does not understand.
//!
//! Appends are **idempotent and replay-safe**. Appending the same record again (same serialized
//! content) is a no-op returning `Ok(())`. Appending an Entry whose sequence or id already exists
//! with different content, or a Run whose id already exists with different content, returns
//! [`ArchiveError::ConflictingAppend`] and changes nothing. This is how the runtime reconciles a
//! retried write after a crash between the Restate state update and this archive.
//!
//! A crash during an append can leave a partial last line without a trailing newline. Reads
//! ignore that torn tail and continue to serve every complete record before it; the next append
//! truncates the file back to the last complete line before writing, so the log returns to valid
//! JSONL. A malformed complete line anywhere else, or an invalid sequence or duplicate id, is
//! reported as [`ArchiveError::Corrupt`] with the one-based line number.
//!
//! [`entries_from`](Archive::entries_from) is the hot path for a runtime Step: it scans the log
//! backwards in 64 KiB chunks and stops as soon as it passes the requested sequence, so a tail
//! read does not parse the whole file.

#![warn(missing_docs)]

mod archive;
mod error;
mod log;
mod maintenance;
mod naming;
mod record;

pub use archive::Archive;
pub use error::ArchiveError;
pub use maintenance::MaintenanceReport;
