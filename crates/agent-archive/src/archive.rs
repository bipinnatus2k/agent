//! The public [`Archive`] API: Conversation logs, Transcripts and content blobs.
//!
//! [`Archive`] owns an archive directory and maps every Conversation id and output reference
//! to one file inside it (see [`crate::naming`] for the file-name encoding). Log mechanics —
//! parsing, validation, idempotent appends and tail reads — live in [`crate::log`].

use std::fs;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};

use agent_core::{ConversationId, Entry, OutputRef, Run, Transcript};
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::error::ArchiveError;
use crate::log;
use crate::naming::encode_name;
use crate::record::{serialize_entry, serialize_run};

/// The run's and entries' serde form, assembled for `Transcript` deserialization.
#[derive(Serialize)]
struct TranscriptParts<'a> {
    runs: &'a [Run],
    entries: &'a [Entry],
}

/// Durable, append-only storage for Conversation Transcripts and content blobs.
///
/// An `Archive` is a directory with one JSONL log per Conversation under `conversations/` and
/// one file per content reference under `blobs/`. All operations are idempotent or fail without
/// changing anything; see the crate documentation for the record, replay and crash rules.
pub struct Archive {
    root: PathBuf,
}

impl Archive {
    /// Opens (and if needed creates) the archive directory at `dir`.
    ///
    /// The `conversations/` and `blobs/` subdirectories are created as needed; no log file is
    /// created until the first append.
    pub fn open(dir: impl Into<PathBuf>) -> Result<Self, ArchiveError> {
        let root = dir.into();
        for name in ["conversations", "blobs"] {
            let path = root.join(name);
            if let Err(source) = fs::create_dir_all(&path) {
                return Err(ArchiveError::Io { path, source });
            }
        }
        Ok(Self { root })
    }

    /// Returns the archive's root directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Appends one Run record to a Conversation's log.
    ///
    /// Appending a Run whose id already exists with the same serialized content is an
    /// idempotent no-op; with different content it is [`ArchiveError::ConflictingAppend`] and
    /// the log is unchanged.
    pub fn append_run(&self, conversation: &ConversationId, run: &Run) -> Result<(), ArchiveError> {
        let path = self.conversation_path(conversation);
        let line = serialize_run(run).map_err(|source| ArchiveError::Serialize {
            path: path.clone(),
            source,
        })?;
        log::append_run(&path, run.id(), &line)
    }

    /// Appends one Entry record to a Conversation's log.
    ///
    /// Appending an Entry whose id or sequence already exists with the same serialized content
    /// is an idempotent no-op. A new Entry's sequence must be exactly one past the last stored
    /// sequence (starting at 0), otherwise [`ArchiveError::SequenceOutOfOrder`]; an existing id
    /// or sequence with different content is [`ArchiveError::ConflictingAppend`]. A failing
    /// append never changes the log.
    pub fn append_entry(
        &self,
        conversation: &ConversationId,
        entry: &Entry,
    ) -> Result<(), ArchiveError> {
        let path = self.conversation_path(conversation);
        let line = serialize_entry(entry).map_err(|source| ArchiveError::Serialize {
            path: path.clone(),
            source,
        })?;
        log::append_entry(&path, entry.meta().id(), entry.meta().sequence(), &line)
    }

    /// Loads a Conversation's full Transcript.
    ///
    /// A torn log tail is ignored. An absent or empty log yields an empty `Transcript`. The
    /// Runs and Entries keep their file order, which is the order they were appended in.
    pub fn load_transcript(
        &self,
        conversation: &ConversationId,
    ) -> Result<Transcript, ArchiveError> {
        let path = self.conversation_path(conversation);
        let loaded = log::load(&path)?;
        let parts = TranscriptParts {
            runs: &loaded.runs,
            entries: &loaded.entries,
        };
        let json = serde_json::to_value(&parts).map_err(|source| ArchiveError::Serialize {
            path: path.clone(),
            source,
        })?;
        serde_json::from_value(json).map_err(|source| ArchiveError::Transcript { path, source })
    }

    /// Returns a Conversation's Entries with a sequence of at least `from_seq`, ascending.
    ///
    /// The log is scanned backwards in 64 KiB chunks and stops as soon as the scan passes the
    /// requested sequence, so reading a recent tail does not parse the log's earlier history.
    /// A `from_seq` of 0 returns all Entries; one beyond the last sequence returns an empty
    /// vector. A torn log tail is ignored.
    pub fn entries_from(
        &self,
        conversation: &ConversationId,
        from_seq: u64,
    ) -> Result<Vec<Entry>, ArchiveError> {
        log::entries_from(&self.conversation_path(conversation), from_seq)
    }

    /// Returns the sequence of the Conversation's last Entry, or `None` if the log has none.
    ///
    /// A torn log tail is ignored; an absent or empty log yields `None`.
    pub fn last_sequence(
        &self,
        conversation: &ConversationId,
    ) -> Result<Option<u64>, ArchiveError> {
        log::last_sequence(&self.conversation_path(conversation))
    }

    /// Stores the bytes for a content reference, idempotently.
    ///
    /// Storing the same bytes again is a no-op; storing different bytes under an existing
    /// reference is [`ArchiveError::BlobConflict`]. An absent reference is written through a
    /// temporary file in the blob directory and an atomic rename, so the blob directory never
    /// holds a partial blob and an existing blob is never overwritten in place.
    pub fn store_blob(&self, reference: &OutputRef, bytes: &[u8]) -> Result<(), ArchiveError> {
        let path = self.blob_path(reference);
        match fs::read(&path) {
            Ok(existing) => return blob_result(reference, &path, &existing, bytes),
            Err(source) if source.kind() != ErrorKind::NotFound => {
                return Err(ArchiveError::Io { path, source });
            }
            Err(_) => {}
        }
        // The blob is absent. Write it to a temporary file in the same directory and rename it
        // into place, so readers never see a partial blob. The temporary name is unique per
        // process; a crash can leave one behind without affecting any read.
        let temp = path.with_extension(format!("tmp{}", std::process::id()));
        if let Err(source) = write_temp_blob(&temp, bytes) {
            let _ = fs::remove_file(&temp);
            return Err(source);
        }
        // Another writer may have stored the blob while the temporary file was written; if so,
        // its content decides, and the existing blob is never overwritten in place.
        match fs::read(&path) {
            Ok(existing) => {
                let _ = fs::remove_file(&temp);
                blob_result(reference, &path, &existing, bytes)
            }
            Err(source) if source.kind() == ErrorKind::NotFound => match fs::rename(&temp, &path) {
                Ok(()) => Ok(()),
                Err(source) => {
                    let _ = fs::remove_file(&temp);
                    Err(ArchiveError::Io { path, source })
                }
            },
            Err(source) => {
                let _ = fs::remove_file(&temp);
                Err(ArchiveError::Io { path, source })
            }
        }
    }

    /// Loads the bytes for a content reference, or `None` if none are stored.
    pub fn load_blob(&self, reference: &OutputRef) -> Result<Option<Vec<u8>>, ArchiveError> {
        let path = self.blob_path(reference);
        match fs::read(&path) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(source) if source.kind() == ErrorKind::NotFound => Ok(None),
            Err(source) => Err(ArchiveError::Io { path, source }),
        }
    }

    /// Returns the output reference that names the SHA-256 digest of `bytes`.
    ///
    /// The reference has the form `sha256:<lowercase hex>`; the same bytes always produce the
    /// same reference and different bytes never share one.
    pub fn content_reference(bytes: &[u8]) -> Result<OutputRef, ArchiveError> {
        let digest = Sha256::digest(bytes);
        let hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
        let value = format!("sha256:{hex}");
        // `OutputRef::new` rejects only the empty string, and a `sha256:` digest is never
        // empty, so this cannot fail for a digest; the error is still mapped rather than
        // unwrapped, keeping the crate panic-free.
        OutputRef::new(value.clone())
            .map_err(|source| ArchiveError::InvalidReference { value, source })
    }

    /// Returns the log file path for a Conversation id.
    fn conversation_path(&self, conversation: &ConversationId) -> PathBuf {
        self.root
            .join("conversations")
            .join(format!("{}.jsonl", encode_name(conversation.as_str())))
    }

    /// Returns the blob file path for an output reference.
    fn blob_path(&self, reference: &OutputRef) -> PathBuf {
        self.root
            .join("blobs")
            .join(format!("{}.blob", encode_name(reference.as_str())))
    }
}

/// Returns `Ok` when the stored bytes match, or [`ArchiveError::BlobConflict`] when they do not.
fn blob_result(
    reference: &OutputRef,
    path: &Path,
    existing: &[u8],
    bytes: &[u8],
) -> Result<(), ArchiveError> {
    if existing == bytes {
        Ok(())
    } else {
        Err(ArchiveError::BlobConflict {
            reference: reference.clone(),
            path: path.to_owned(),
        })
    }
}

/// Writes blob bytes to a temporary file and flushes them to the OS.
fn write_temp_blob(temp: &Path, bytes: &[u8]) -> Result<(), ArchiveError> {
    let mut file = fs::File::create(temp).map_err(|source| ArchiveError::Io {
        path: temp.to_owned(),
        source,
    })?;
    file.write_all(bytes).map_err(|source| ArchiveError::Io {
        path: temp.to_owned(),
        source,
    })?;
    file.flush().map_err(|source| ArchiveError::Io {
        path: temp.to_owned(),
        source,
    })
}
