//! Archive maintenance: idle-log compression, retention pruning and blob garbage collection.
//!
//! One [`Archive::maintain`] pass runs three steps in order: retention pruning removes old
//! Conversation logs (plaintext or compressed); idle plaintext logs are compressed with zstd and
//! keep their modification time; and blobs referenced by no remaining log are deleted.

use std::collections::HashSet;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use agent_core::{EntryKind, ToolOutput};

use crate::archive::Archive;
use crate::error::ArchiveError;
use crate::log;
use crate::naming::encode_name;

/// zstd compression level used for idle Conversation logs.
const COMPRESSION_LEVEL: i32 = 3;

/// A summary of the work one [`Archive::maintain`] pass performed.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MaintenanceReport {
    /// Number of idle plaintext logs compressed to `.jsonl.zst` in this pass.
    pub compressed: usize,
    /// Number of Conversation logs deleted by the retention limit in this pass.
    pub pruned_logs: usize,
    /// Number of unreferenced blobs deleted in this pass.
    pub pruned_blobs: usize,
}

impl Archive {
    /// Runs one maintenance pass over the archive at the time `now`.
    ///
    /// The steps run in this order:
    ///
    /// 1. **Retention.** When `retention` is `Some(retention)`, every Conversation log under
    ///    `conversations/` whose modification time is at or before `now - retention` is deleted.
    ///    Both plaintext (`x*.jsonl`) and compressed (`x*.jsonl.zst`) logs count toward
    ///    [`MaintenanceReport::pruned_logs`].
    /// 2. **Compression.** Every remaining plaintext `x*.jsonl` whose modification time is at or
    ///    before `now - compress_after` is compressed with zstd into the sibling `x*.jsonl.zst`.
    ///    The compressed file keeps the plaintext file's modification time, replaces any stale
    ///    `.jsonl.zst` left by a crash, and only then is the plaintext file removed. If the
    ///    plaintext file's size or modification time changes while it is being compressed (a
    ///    writer appended to it), compression is abandoned and the plaintext file is kept. Each
    ///    compressed log counts toward [`MaintenanceReport::compressed`].
    /// 3. **Blob garbage collection.** Every remaining Conversation log (plaintext and
    ///    `.jsonl.zst`) is scanned for blob references in external tool outputs and tool-result
    ///    images. Every unreferenced `x*.blob` under `blobs/` is deleted and counted toward
    ///    [`MaintenanceReport::pruned_blobs`]. If any remaining log cannot be scanned or parsed,
    ///    blob garbage collection is skipped, no blob is deleted, and that error is returned.
    ///
    /// A missing `conversations/` or `blobs/` directory is treated as empty.
    ///
    /// # Errors
    ///
    /// Returns an [`ArchiveError`] when a file or directory operation fails, when compression
    /// fails, or when a remaining log cannot be scanned for blob garbage collection.
    pub fn maintain(
        &self,
        now: SystemTime,
        compress_after: Duration,
        retention: Option<Duration>,
    ) -> Result<MaintenanceReport, ArchiveError> {
        let conversations = self.root().join("conversations");
        let blobs = self.root().join("blobs");
        let mut report = MaintenanceReport::default();

        if let Some(retention) = retention
            && let Some(cutoff) = now.checked_sub(retention)
        {
            prune_logs(&conversations, cutoff, &mut report)?;
        }

        if let Some(cutoff) = now.checked_sub(compress_after) {
            compress_idle_logs(&conversations, cutoff, &mut report)?;
        }

        prune_blobs(&conversations, &blobs, &mut report)?;

        Ok(report)
    }
}

/// Returns whether `name` is a plaintext Conversation log file name (`x*.jsonl`).
fn is_plain_log_name(name: &str) -> bool {
    name.starts_with('x') && name.ends_with(".jsonl")
}

/// Returns whether `name` is a compressed Conversation log file name (`x*.jsonl.zst`).
fn is_compressed_log_name(name: &str) -> bool {
    name.starts_with('x') && name.ends_with(".jsonl.zst")
}

/// Returns whether `name` is a Conversation log file name, plaintext or compressed.
fn is_log_name(name: &str) -> bool {
    is_plain_log_name(name) || is_compressed_log_name(name)
}

/// Returns whether `name` is a content blob file name (`x*.blob`).
fn is_blob_name(name: &str) -> bool {
    name.starts_with('x') && name.ends_with(".blob")
}

/// Lists the regular Conversation log files in `conversations`.
fn log_files(conversations: &Path) -> Result<Vec<(PathBuf, String)>, ArchiveError> {
    let entries = match fs::read_dir(conversations) {
        Ok(entries) => entries,
        Err(source) if source.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(source) => {
            return Err(ArchiveError::Io {
                path: conversations.to_owned(),
                source,
            });
        }
    };
    let mut files = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|source| ArchiveError::Io {
            path: conversations.to_owned(),
            source,
        })?;
        let path = entry.path();
        let Some(name) = path
            .file_name()
            .and_then(|name| name.to_str())
            .map(str::to_owned)
        else {
            continue;
        };
        if !is_log_name(&name) {
            continue;
        }
        let metadata = match fs::metadata(&path) {
            Ok(metadata) => metadata,
            Err(source) if source.kind() == io::ErrorKind::NotFound => continue,
            Err(source) => {
                return Err(ArchiveError::Io { path, source });
            }
        };
        if metadata.is_file() {
            files.push((path, name));
        }
    }
    Ok(files)
}

/// Deletes every Conversation log in `conversations` modified at or before `cutoff`.
fn prune_logs(
    conversations: &Path,
    cutoff: SystemTime,
    report: &mut MaintenanceReport,
) -> Result<(), ArchiveError> {
    for (path, _name) in log_files(conversations)? {
        let metadata = match fs::metadata(&path) {
            Ok(metadata) => metadata,
            Err(source) if source.kind() == io::ErrorKind::NotFound => continue,
            Err(source) => {
                return Err(ArchiveError::Io { path, source });
            }
        };
        let modified = metadata.modified().map_err(|source| ArchiveError::Io {
            path: path.clone(),
            source,
        })?;
        if modified > cutoff {
            continue;
        }
        match fs::remove_file(&path) {
            Ok(()) => report.pruned_logs += 1,
            Err(source) if source.kind() == io::ErrorKind::NotFound => {}
            Err(source) => {
                return Err(ArchiveError::Io { path, source });
            }
        }
    }
    Ok(())
}

/// Compresses every idle plaintext log in `conversations`.
fn compress_idle_logs(
    conversations: &Path,
    cutoff: SystemTime,
    report: &mut MaintenanceReport,
) -> Result<(), ArchiveError> {
    for (path, name) in log_files(conversations)? {
        if !is_plain_log_name(&name) {
            continue;
        }
        if compress_log_if_idle(&path, cutoff)? {
            report.compressed += 1;
        }
    }
    Ok(())
}

/// Compresses one plaintext log if it is old enough, returning whether it was compressed.
fn compress_log_if_idle(path: &Path, cutoff: SystemTime) -> Result<bool, ArchiveError> {
    let before = match fs::metadata(path) {
        Ok(metadata) => metadata,
        Err(source) if source.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(source) => {
            return Err(ArchiveError::Io {
                path: path.to_owned(),
                source,
            });
        }
    };
    if !before.is_file() {
        return Ok(false);
    }
    let before_modified = before.modified().map_err(|source| ArchiveError::Io {
        path: path.to_owned(),
        source,
    })?;
    if before_modified > cutoff {
        return Ok(false);
    }
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(source) if source.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(source) => {
            return Err(ArchiveError::Io {
                path: path.to_owned(),
                source,
            });
        }
    };
    if source_changed(path, before.len(), before_modified)? {
        return Ok(false);
    }
    let compressed =
        zstd::bulk::compress(&bytes, COMPRESSION_LEVEL).map_err(|source| ArchiveError::Io {
            path: path.to_owned(),
            source,
        })?;
    if source_changed(path, before.len(), before_modified)? {
        return Ok(false);
    }
    let target = log::compressed_path(path);
    let temp = log::temp_sibling(&target);
    if let Err(error) = write_temp_compressed(&temp, &compressed, before_modified) {
        let _ = fs::remove_file(&temp);
        return Err(error);
    }
    if source_changed(path, before.len(), before_modified)? {
        let _ = fs::remove_file(&temp);
        return Ok(false);
    }
    if let Err(error) = replace_file(&temp, &target) {
        let _ = fs::remove_file(&temp);
        return Err(error);
    }
    if source_changed(path, before.len(), before_modified)? {
        // A write landed while the compressed copy was being committed: keep the plaintext
        // log and discard the compressed snapshot.
        let _ = fs::remove_file(&target);
        return Ok(false);
    }
    match fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(source) if source.kind() == io::ErrorKind::NotFound => Ok(true),
        Err(source) => Err(ArchiveError::Io {
            path: path.to_owned(),
            source,
        }),
    }
}

/// Returns whether `path` no longer has the given size and modification time.
fn source_changed(path: &Path, len: u64, modified: SystemTime) -> Result<bool, ArchiveError> {
    let current = match fs::metadata(path) {
        Ok(metadata) => metadata,
        Err(source) if source.kind() == io::ErrorKind::NotFound => return Ok(true),
        Err(source) => {
            return Err(ArchiveError::Io {
                path: path.to_owned(),
                source,
            });
        }
    };
    let current_modified = current.modified().map_err(|source| ArchiveError::Io {
        path: path.to_owned(),
        source,
    })?;
    Ok(current.len() != len || current_modified != modified)
}

/// Writes compressed bytes to a temporary file, flushes them and preserves the modification time.
fn write_temp_compressed(
    temp: &Path,
    bytes: &[u8],
    modified: SystemTime,
) -> Result<(), ArchiveError> {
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
    })?;
    file.set_modified(modified)
        .map_err(|source| ArchiveError::Io {
            path: temp.to_owned(),
            source,
        })
}

/// Renames `temp` to `target`, replacing an existing target safely.
fn replace_file(temp: &Path, target: &Path) -> Result<(), ArchiveError> {
    match fs::rename(temp, target) {
        Ok(()) => return Ok(()),
        Err(source) if source.kind() == io::ErrorKind::NotFound => {
            return Err(ArchiveError::Io {
                path: temp.to_owned(),
                source,
            });
        }
        Err(_) => {}
    }
    // The platform refused to replace an existing destination (Windows). Move the stale target
    // aside, put the new file in place, and restore the old one if that fails.
    let backup = log::temp_sibling(target);
    match fs::rename(target, &backup) {
        Ok(()) => {}
        Err(source) if source.kind() == io::ErrorKind::NotFound => {
            return fs::rename(temp, target).map_err(|source| ArchiveError::Io {
                path: target.to_owned(),
                source,
            });
        }
        Err(source) => {
            return Err(ArchiveError::Io {
                path: target.to_owned(),
                source,
            });
        }
    }
    match fs::rename(temp, target) {
        Ok(()) => {
            let _ = fs::remove_file(&backup);
            Ok(())
        }
        Err(source) => {
            let _ = fs::rename(&backup, target);
            Err(ArchiveError::Io {
                path: target.to_owned(),
                source,
            })
        }
    }
}

/// Deletes every blob in `blobs` not referenced by a remaining Conversation log.
fn prune_blobs(
    conversations: &Path,
    blobs: &Path,
    report: &mut MaintenanceReport,
) -> Result<(), ArchiveError> {
    let referenced = referenced_blobs(conversations)?;
    let entries = match fs::read_dir(blobs) {
        Ok(entries) => entries,
        Err(source) if source.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(source) => {
            return Err(ArchiveError::Io {
                path: blobs.to_owned(),
                source,
            });
        }
    };
    for entry in entries {
        let entry = entry.map_err(|source| ArchiveError::Io {
            path: blobs.to_owned(),
            source,
        })?;
        let path = entry.path();
        let Some(name) = path
            .file_name()
            .and_then(|name| name.to_str())
            .map(str::to_owned)
        else {
            continue;
        };
        if !is_blob_name(&name) || referenced.contains(&name) {
            continue;
        }
        let metadata = match fs::metadata(&path) {
            Ok(metadata) => metadata,
            Err(source) if source.kind() == io::ErrorKind::NotFound => continue,
            Err(source) => {
                return Err(ArchiveError::Io { path, source });
            }
        };
        if !metadata.is_file() {
            continue;
        }
        match fs::remove_file(&path) {
            Ok(()) => report.pruned_blobs += 1,
            Err(source) if source.kind() == io::ErrorKind::NotFound => {}
            Err(source) => {
                return Err(ArchiveError::Io { path, source });
            }
        }
    }
    Ok(())
}

/// Collects the blob file names referenced by every remaining Conversation log.
fn referenced_blobs(conversations: &Path) -> Result<HashSet<String>, ArchiveError> {
    let mut referenced = HashSet::new();
    for (path, _name) in log_files(conversations)? {
        let loaded = log::load_for_scan(&path)?;
        for entry in &loaded.entries {
            if let EntryKind::ToolResult {
                output: ToolOutput::External { reference, .. },
                ..
            } = entry.kind()
            {
                referenced.insert(blob_file_name(reference.as_str()));
            }
            for image in entry.tool_images() {
                referenced.insert(blob_file_name(image.reference().as_str()));
            }
        }
    }
    Ok(referenced)
}

/// Returns the blob file name that stores the output reference `reference`.
fn blob_file_name(reference: &str) -> String {
    format!("{}.blob", encode_name(reference))
}
