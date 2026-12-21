//! The Conversation log file: JSONL parsing, validation, appends and tail reads.
//!
//! One Conversation is one JSONL file. Every complete line is one JSON record envelope (see
//! [`crate::record`]); a crash during an append can leave a torn tail after the last complete
//! line, which reads ignore and the next append truncates away. This module owns everything
//! that touches the log file's bytes, while [`crate::archive`] decides what is stored where.
//!
//! Everything works on the log's tail. Loading a whole log ([`load`]) parses and validates
//! every line, but the tail paths — [`entries_from`], [`last_sequence`] and every append —
//! scan the file backwards in chunks and parse only the lines they visit, so a runtime Step
//! or a retried write never re-reads a conversation's whole history. Only the run-append
//! duplicate check still scans the whole file, and runs are recorded rarely.

use std::collections::HashSet;
use std::ffi::OsString;
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use agent_core::{Entry, EntryId, Run, RunId};

use crate::error::ArchiveError;
use crate::record::LogRecord;

/// Size of one chunk in the backwards tail scan.
const READ_CHUNK: usize = 64 * 1024;

/// Counter making temporary sibling file names unique within this process.
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// One parsed log line with its one-based line number.
pub(crate) struct StoredLine {
    /// The one-based line number.
    pub(crate) number: usize,
    /// The parsed record; a line that fails to parse never becomes a `StoredLine`.
    pub(crate) record: LogRecord,
}

/// A log loaded for Transcript assembly: Runs and Entries in file order.
pub(crate) struct LoadedLog {
    /// All Runs in file order.
    pub(crate) runs: Vec<Run>,
    /// All Entries in file order; validated to have contiguous sequences from 0.
    pub(crate) entries: Vec<Entry>,
}

/// Returns the compressed sibling path for a plaintext log path (`<path>.zst`).
pub(crate) fn compressed_path(path: &Path) -> PathBuf {
    let mut compressed = path.as_os_str().to_owned();
    compressed.push(".zst");
    PathBuf::from(compressed)
}

/// Returns whether `path` names a compressed log file (a name ending in `.jsonl.zst`).
pub(crate) fn is_compressed_path(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.ends_with(".jsonl.zst"))
}

/// Returns a unique temporary sibling path next to `path` for atomic replacement writes.
pub(crate) fn temp_sibling(path: &Path) -> PathBuf {
    let mut name = path.file_name().map_or_else(OsString::new, OsString::from);
    let serial = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    name.push(format!(".tmp{}-{serial}", std::process::id()));
    path.with_file_name(name)
}

/// Decodes zstd-compressed log bytes, naming `path` in I/O errors.
fn decode_zstd(path: &Path, encoded: &[u8]) -> Result<Vec<u8>, ArchiveError> {
    zstd::stream::decode_all(encoded).map_err(|source| ArchiveError::Io {
        path: path.to_owned(),
        source,
    })
}

/// Reads a file's bytes, treating an absent file as empty.
///
/// When the plaintext log is absent but its compressed `.jsonl.zst` sibling exists, the
/// compressed bytes are decoded in memory; this keeps reads transparent for compressed logs.
fn read_file(path: &Path) -> Result<Vec<u8>, ArchiveError> {
    match fs::read(path) {
        Ok(bytes) => Ok(bytes),
        Err(source) if source.kind() == io::ErrorKind::NotFound => {
            let compressed = compressed_path(path);
            match fs::read(&compressed) {
                Ok(encoded) => decode_zstd(&compressed, &encoded),
                Err(source) if source.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
                Err(source) => Err(ArchiveError::Io {
                    path: compressed,
                    source,
                }),
            }
        }
        Err(source) => Err(ArchiveError::Io {
            path: path.to_owned(),
            source,
        }),
    }
}

/// Writes `bytes` to a temporary file and flushes them to the OS.
fn write_bytes_flushed(path: &Path, bytes: &[u8]) -> Result<(), ArchiveError> {
    let mut file = fs::File::create(path).map_err(|source| ArchiveError::Io {
        path: path.to_owned(),
        source,
    })?;
    file.write_all(bytes).map_err(|source| ArchiveError::Io {
        path: path.to_owned(),
        source,
    })?;
    file.flush().map_err(|source| ArchiveError::Io {
        path: path.to_owned(),
        source,
    })
}

/// Decodes a compressed log into its plaintext sibling if only `.jsonl.zst` exists.
///
/// The plaintext bytes are written to a temporary file next to `path` and renamed into place,
/// so a crash never leaves a partial plaintext log. The compressed file is removed after the
/// rename. An existing plaintext log always wins; a leftover compressed sibling is removed
/// because it is stale (a crash can leave both after rehydration or compression).
fn rehydrate_if_compressed(path: &Path) -> Result<(), ArchiveError> {
    let compressed = compressed_path(path);
    match fs::metadata(path) {
        Ok(_) => {
            return match fs::remove_file(&compressed) {
                Ok(()) => Ok(()),
                Err(source) if source.kind() == io::ErrorKind::NotFound => Ok(()),
                Err(source) => Err(ArchiveError::Io {
                    path: compressed,
                    source,
                }),
            };
        }
        Err(source) if source.kind() == io::ErrorKind::NotFound => {}
        Err(source) => {
            return Err(ArchiveError::Io {
                path: path.to_owned(),
                source,
            });
        }
    }
    let encoded = match fs::read(&compressed) {
        Ok(encoded) => encoded,
        Err(source) if source.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(source) => {
            return Err(ArchiveError::Io {
                path: compressed,
                source,
            });
        }
    };
    let bytes = decode_zstd(&compressed, &encoded)?;
    let temp = temp_sibling(path);
    if let Err(error) = write_bytes_flushed(&temp, &bytes) {
        let _ = fs::remove_file(&temp);
        return Err(error);
    }
    if let Err(source) = fs::rename(&temp, path) {
        let _ = fs::remove_file(&temp);
        return Err(ArchiveError::Io {
            path: path.to_owned(),
            source,
        });
    }
    match fs::remove_file(&compressed) {
        Ok(()) => Ok(()),
        Err(source) if source.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(source) => Err(ArchiveError::Io {
            path: compressed,
            source,
        }),
    }
}

/// Reads and parses the whole log file, tolerating a torn final tail.
///
/// Returns the parsed lines in file order and the byte offset just past the last complete
/// newline-terminated line that parsed successfully. A file that does not exist is an empty log.
/// With `strict` false, a parse failure in the file's last complete line is ignored as a crash
/// mid-append; with `strict` true every complete line must parse. Anywhere earlier a parse
/// failure is [`ArchiveError::Corrupt`] with the one-based line number.
fn parse_bytes(
    path: &Path,
    bytes: &[u8],
    strict: bool,
) -> Result<(Vec<StoredLine>, u64), ArchiveError> {
    let last_newline = bytes.iter().rposition(|&byte| byte == b'\n');
    let mut lines = Vec::new();
    let mut valid_end = 0u64;
    let mut line_start = 0usize;
    let mut number = 0usize;
    while line_start < bytes.len() {
        let relative = match bytes[line_start..].iter().position(|&byte| byte == b'\n') {
            Some(relative) => relative,
            // Bytes after the last newline never form a complete line; ignore the torn tail.
            None => break,
        };
        let end = line_start + relative;
        number += 1;
        let is_last_complete = Some(end) == last_newline;
        match serde_json::from_slice::<LogRecord>(&bytes[line_start..end]) {
            Ok(record) => {
                valid_end = (end + 1) as u64;
                lines.push(StoredLine { number, record });
            }
            // A parse failure in the last complete line is a crash mid-append; ignore it like
            // any other torn tail. Anywhere earlier it is corruption.
            Err(_) if !strict && is_last_complete => {}
            Err(source) => {
                return Err(ArchiveError::Corrupt {
                    path: path.to_owned(),
                    line: number,
                    reason: source.to_string(),
                });
            }
        }
        line_start = end + 1;
    }
    Ok((lines, valid_end))
}

/// Validates the structural rules a loaded log must satisfy.
///
/// Entry and Run ids must be unique, entry sequences must be contiguous 0, 1, 2, ... in file
/// order, and every entry's Run must be recorded somewhere in the log. The Run check runs after
/// all lines have been read because a Run may legitimately be recorded after its Entries.
fn validate_lines(path: &Path, lines: &[StoredLine]) -> Result<(), ArchiveError> {
    let mut run_ids = HashSet::new();
    let mut entry_ids = HashSet::new();
    let mut entry_count = 0u64;
    for stored in lines {
        match &stored.record {
            LogRecord::Run { run } => {
                if !run_ids.insert(run.id().clone()) {
                    return Err(ArchiveError::Corrupt {
                        path: path.to_owned(),
                        line: stored.number,
                        reason: format!("duplicate run id `{}`", run.id()),
                    });
                }
            }
            LogRecord::Entry { entry } => {
                let id = entry.meta().id();
                if !entry_ids.insert(id.clone()) {
                    return Err(ArchiveError::Corrupt {
                        path: path.to_owned(),
                        line: stored.number,
                        reason: format!("duplicate entry id `{id}`"),
                    });
                }
                if entry.meta().sequence() != entry_count {
                    return Err(ArchiveError::Corrupt {
                        path: path.to_owned(),
                        line: stored.number,
                        reason: format!(
                            "entry sequence {} does not follow the previous entries; expected {entry_count}",
                            entry.meta().sequence()
                        ),
                    });
                }
                entry_count += 1;
            }
            LogRecord::Unknown => {}
        }
    }
    for stored in lines {
        if let LogRecord::Entry { entry } = &stored.record
            && !run_ids.contains(entry.meta().run_id())
        {
            return Err(ArchiveError::Corrupt {
                path: path.to_owned(),
                line: stored.number,
                reason: format!(
                    "entry `{}` refers to run `{}` which is not recorded in the log",
                    entry.meta().id(),
                    entry.meta().run_id()
                ),
            });
        }
    }
    Ok(())
}

/// Loads the whole log for Transcript assembly, validating its structure.
pub(crate) fn load(path: &Path) -> Result<LoadedLog, ArchiveError> {
    let bytes = read_file(path)?;
    load_bytes(path, &bytes, false)
}

/// Loads a log's entries strictly for a whole-archive scan such as blob garbage collection.
///
/// `path` may be either a plaintext log path or a compressed `.jsonl.zst` path. Compressed
/// files are decoded directly. Every complete line must parse, and the log's structure is
/// validated, so corruption is reported rather than tolerated.
pub(crate) fn load_for_scan(path: &Path) -> Result<LoadedLog, ArchiveError> {
    let bytes = if is_compressed_path(path) {
        let encoded = fs::read(path).map_err(|source| ArchiveError::Io {
            path: path.to_owned(),
            source,
        })?;
        decode_zstd(path, &encoded)?
    } else {
        read_file(path)?
    };
    load_bytes(path, &bytes, true)
}

/// Parses and validates log bytes, then splits Runs and Entries in file order.
fn load_bytes(path: &Path, bytes: &[u8], strict: bool) -> Result<LoadedLog, ArchiveError> {
    let (lines, _) = parse_bytes(path, bytes, strict)?;
    validate_lines(path, &lines)?;
    let mut runs = Vec::new();
    let mut entries = Vec::new();
    for line in lines {
        match line.record {
            LogRecord::Run { run } => runs.push(run),
            LogRecord::Entry { entry } => entries.push(entry),
            LogRecord::Unknown => {}
        }
    }
    Ok(LoadedLog { runs, entries })
}

/// Returns whether a stored line is the same record as the given serialized line.
///
/// The primary comparison is the exact stored line bytes. As a tolerant fallback, a stored line
/// that reserializes to exactly `line` also counts as the same record, so a replay stays
/// idempotent even if the stored JSON differed only in insignificant formatting.
fn same_record(record: &LogRecord, stored_line: &[u8], line: &str) -> bool {
    stored_line == line.as_bytes() || crate::record::matches_line(record, line)
}

/// Builds the byte needle `"id":<json string of value>` for an Entry or Run id.
///
/// In compact `serde_json` output the id of an Entry or Run always appears in exactly this
/// structural form, and every quote inside a string value is escaped, so the needle can only
/// occur at structural positions — never inside another string's value. A match is still only
/// a candidate: the line is parsed and the record kind and id are checked before it counts.
///
/// The anchor is the `:` at offset 4; colons are far rarer than quotes in JSON, so scanning
/// for the anchor skips most of the file's bytes.
fn id_needle(value: &str) -> (Vec<u8>, usize) {
    let mut needle = b"\"id\":".to_vec();
    // Serializing a string with `serde_json` never fails; the fallback is unreachable but
    // keeps the crate panic-free.
    let json = serde_json::to_string(value).unwrap_or_else(|_| "\"\"".to_owned());
    needle.extend_from_slice(json.as_bytes());
    (needle, 4)
}

/// Calls `hit` with the start position of every occurrence of `needle` in `haystack`, in
/// ascending order, until `hit` returns `false`.
///
/// Candidates are located word-at-a-time: eight aligned bytes are tested for the needle's
/// anchor byte with a couple of word operations (SWAR), and only words containing the anchor
/// are examined byte-wise. This is used by the run-append duplicate check, which scans the
/// whole log for the Run's id; runs are recorded rarely, so the linear scan is acceptable.
fn for_each_needle_position(
    haystack: &[u8],
    needle: &[u8],
    anchor_offset: usize,
    hit: &mut impl FnMut(usize) -> bool,
) {
    let anchor = needle[anchor_offset];
    let broadcast = u64::from_ne_bytes([anchor; 8]);
    let low_bits = 0x0101_0101_0101_0101_u64;
    let high_bits = 0x8080_8080_8080_8080_u64;
    // A word "contains" the anchor when any of its bytes equals it: the classic SWAR
    // has-zero-byte test applied to `word ^ broadcast`.
    let has_anchor = |word: u64| {
        let xored = word ^ broadcast;
        xored.wrapping_sub(low_bits) & !xored & high_bits != 0
    };
    let (words, _rest) = haystack.as_chunks::<8>();
    for (word_index, &chunk) in words.iter().enumerate() {
        if has_anchor(u64::from_ne_bytes(chunk)) {
            for lane in 0..8 {
                let position = word_index * 8 + lane;
                if haystack[position] == anchor
                    && !try_hit(haystack, needle, anchor_offset, position, hit)
                {
                    return;
                }
            }
        }
    }
    for position in words.len() * 8..haystack.len() {
        if haystack[position] == anchor && !try_hit(haystack, needle, anchor_offset, position, hit)
        {
            return;
        }
    }
}

/// Invokes `hit` for a needle occurrence whose anchor sits at `position`, if the full needle
/// matches there. Returns whether to keep scanning.
fn try_hit(
    haystack: &[u8],
    needle: &[u8],
    anchor_offset: usize,
    position: usize,
    hit: &mut impl FnMut(usize) -> bool,
) -> bool {
    let Some(start) = position.checked_sub(anchor_offset) else {
        return true;
    };
    let end = start + needle.len();
    if end > haystack.len() || &haystack[start..end] != needle {
        return true;
    }
    hit(start)
}

/// Returns the bounds of the complete line containing byte `position`, if it has a newline.
///
/// A candidate past the file's last newline lies in the torn tail and has no complete line.
fn line_bounds(bytes: &[u8], position: usize) -> Option<(usize, usize)> {
    let start = bytes[..position]
        .iter()
        .rposition(|&byte| byte == b'\n')
        .map_or(0, |index| index + 1);
    let end = start + bytes[start..].iter().position(|&byte| byte == b'\n')?;
    Some((start, end))
}

/// Returns the one-based number of the complete line starting at `start`.
fn line_number(bytes: &[u8], start: usize) -> usize {
    1 + bytes[..start].iter().filter(|&&byte| byte == b'\n').count()
}

/// Finds the first candidate line whose parsed record satisfies `matches`.
///
/// Used by the run-append duplicate check, which holds the whole log in memory. Returns the
/// one-based line number, the exact stored line bytes and the parsed record.
fn first_candidate(
    bytes: &[u8],
    (needle, anchor_offset): &(Vec<u8>, usize),
    matches: &impl Fn(&LogRecord) -> bool,
) -> Option<(usize, Vec<u8>, LogRecord)> {
    let mut found = None;
    for_each_needle_position(bytes, needle, *anchor_offset, &mut |start| {
        let Some((line_start, line_end)) = line_bounds(bytes, start) else {
            return true;
        };
        if let Ok(record) = serde_json::from_slice::<LogRecord>(&bytes[line_start..line_end])
            && matches(&record)
        {
            found = Some((
                line_number(bytes, line_start),
                bytes[line_start..line_end].to_vec(),
                record,
            ));
            return false;
        }
        true
    });
    found
}

/// The backwards complete-line walker shared by every tail read.
///
/// It walks a file's complete newline-terminated lines newest-first without reading the whole
/// file: input arrives chunk by chunk, highest chunk first, and the one line that straddles a
/// chunk boundary is assembled from its two halves.
struct ReverseLines {
    /// Later bytes of the one line that straddles the current chunk's lower boundary, in file
    /// order; its earlier bytes end at the lowest newline of the chunk above. Empty when no
    /// line straddles a boundary.
    pending: Vec<u8>,
    /// Whether the file's last newline has been located and any torn tail behind it dropped.
    tail_resolved: bool,
}

impl ReverseLines {
    /// Creates a walker for one backwards pass over a file.
    fn new() -> Self {
        Self {
            pending: Vec::new(),
            tail_resolved: false,
        }
    }

    /// Processes one chunk — the bytes covering the absolute range starting at `chunk_start` —
    /// and feeds every complete line that ends inside it to `visit`, newest-first, as
    /// `(line start offset, line bytes without the newline)`.
    ///
    /// Returns whether the walk should continue with the next lower chunk.
    fn feed(
        &mut self,
        chunk_start: u64,
        chunk: &[u8],
        visit: &mut impl FnMut(u64, &[u8]) -> Result<bool, ArchiveError>,
    ) -> Result<bool, ArchiveError> {
        let mut limit = chunk.len();
        if !self.tail_resolved {
            match chunk.iter().rposition(|&byte| byte == b'\n') {
                Some(index) => {
                    // Bytes after the file's last newline are a torn tail; drop them.
                    limit = index + 1;
                    self.tail_resolved = true;
                }
                // No newline in this chunk: all of it is torn tail.
                None => return Ok(true),
            }
        }
        let data = &chunk[..limit];
        if let Some(last) = data.iter().rposition(|&byte| byte == b'\n') {
            // The line straddling the upper boundary ends at the newline above; its earlier
            // bytes follow this chunk's last newline and its later bytes are `pending`.
            if !self.pending.is_empty() || last + 1 < data.len() {
                let start = chunk_start + last as u64 + 1;
                let text = assemble(&data[last + 1..], &self.pending);
                if !visit(start, &text)? {
                    return Ok(false);
                }
            }
            self.pending.clear();
            // Complete lines between newlines within this chunk, newest first.
            let mut end = last;
            while let Some(start_index) = data[..end].iter().rposition(|&byte| byte == b'\n') {
                let start = chunk_start + start_index as u64 + 1;
                let text = assemble(&data[start_index + 1..end], &[]);
                if !visit(start, &text)? {
                    return Ok(false);
                }
                end = start_index;
            }
            if chunk_start == 0 {
                // The oldest line in the file starts at the file's first byte.
                let text = assemble(&data[..end], &[]);
                if !text.is_empty() && !visit(0, &text)? {
                    return Ok(false);
                }
                return Ok(false);
            }
            // The line ending at the lowest newline in this chunk continues below.
            self.pending = data[..end].to_vec();
            return Ok(true);
        }
        // The whole chunk is one more earlier portion of the pending line.
        self.pending.splice(0..0, chunk.iter().copied());
        if chunk_start == 0 && !self.pending.is_empty() {
            let text = std::mem::take(&mut self.pending);
            if !visit(0, &text)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// Joins a line's earlier and later portions into one owned buffer.
fn assemble(head: &[u8], tail: &[u8]) -> Vec<u8> {
    let mut text = Vec::with_capacity(head.len() + tail.len());
    text.extend_from_slice(head);
    text.extend_from_slice(tail);
    text
}

/// The byte source a log read walks: the plaintext file, or its decoded compressed sibling.
enum LogSource {
    /// The plaintext log exists and is read from disk in chunks.
    File {
        /// Path of the plaintext log.
        path: PathBuf,
    },
    /// Only the compressed `.jsonl.zst` log exists; its decoded bytes are held in memory.
    Memory {
        /// Decoded plaintext bytes.
        bytes: Vec<u8>,
    },
    /// Neither the plaintext nor the compressed log exists.
    Missing,
}

impl LogSource {
    /// Opens a log for reading, preferring the plaintext file and decoding `.jsonl.zst` only
    /// when the plaintext log is absent.
    fn open(path: &Path) -> Result<Self, ArchiveError> {
        match fs::File::open(path) {
            Ok(_) => {
                return Ok(Self::File {
                    path: path.to_owned(),
                });
            }
            Err(source) if source.kind() == io::ErrorKind::NotFound => {}
            Err(source) => {
                return Err(ArchiveError::Io {
                    path: path.to_owned(),
                    source,
                });
            }
        }
        let compressed = compressed_path(path);
        match fs::read(&compressed) {
            Ok(encoded) => Ok(Self::Memory {
                bytes: decode_zstd(&compressed, &encoded)?,
            }),
            Err(source) if source.kind() == io::ErrorKind::NotFound => Ok(Self::Missing),
            Err(source) => Err(ArchiveError::Io {
                path: compressed,
                source,
            }),
        }
    }

    /// Reads the log's complete lines newest-first, in [`READ_CHUNK`] chunks from the end.
    ///
    /// The walk stops as soon as `visit` returns `false`. Bytes after the file's last newline (a
    /// torn tail) are never delivered, and a missing file delivers nothing. Lines that straddle
    /// chunk boundaries are assembled before delivery.
    fn for_each_tail_line(
        &self,
        visit: &mut impl FnMut(u64, &[u8]) -> Result<bool, ArchiveError>,
    ) -> Result<(), ArchiveError> {
        match self {
            Self::File { path } => for_each_file_tail_line(path, visit),
            Self::Memory { bytes } => {
                let mut walker = ReverseLines::new();
                let mut pos = bytes.len();
                while pos > 0 {
                    let chunk_start = pos.saturating_sub(READ_CHUNK);
                    if !walker.feed(chunk_start as u64, &bytes[chunk_start..pos], visit)? {
                        return Ok(());
                    }
                    pos = chunk_start;
                }
                Ok(())
            }
            Self::Missing => Ok(()),
        }
    }

    /// Counts the newline bytes before `start`.
    fn count_newlines_before(&self, start: u64) -> Result<u64, ArchiveError> {
        match self {
            Self::File { path } => count_file_newlines_before(path, start),
            Self::Memory { bytes } => {
                let end = usize::try_from(start)
                    .unwrap_or(usize::MAX)
                    .min(bytes.len());
                Ok(bytes[..end].iter().filter(|&&byte| byte == b'\n').count() as u64)
            }
            Self::Missing => Ok(0),
        }
    }
}

/// Reads a plaintext log's complete lines newest-first from the file in chunks.
fn for_each_file_tail_line(
    path: &Path,
    visit: &mut impl FnMut(u64, &[u8]) -> Result<bool, ArchiveError>,
) -> Result<(), ArchiveError> {
    let mut file = match fs::File::open(path) {
        Ok(file) => file,
        Err(source) if source.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(source) => {
            return Err(ArchiveError::Io {
                path: path.to_owned(),
                source,
            });
        }
    };
    let file_len = file
        .metadata()
        .map_err(|source| ArchiveError::Io {
            path: path.to_owned(),
            source,
        })?
        .len();
    let mut walker = ReverseLines::new();
    let mut pos = file_len;
    while pos > 0 {
        let chunk_start = pos.saturating_sub(READ_CHUNK as u64);
        let chunk_len = (pos - chunk_start) as usize;
        let mut chunk = vec![0u8; chunk_len];
        file.seek(SeekFrom::Start(chunk_start))
            .map_err(|source| ArchiveError::Io {
                path: path.to_owned(),
                source,
            })?;
        file.read_exact(&mut chunk)
            .map_err(|source| ArchiveError::Io {
                path: path.to_owned(),
                source,
            })?;
        if !walker.feed(chunk_start, &chunk, visit)? {
            return Ok(());
        }
        pos = chunk_start;
    }
    Ok(())
}

/// Scans the log backwards from the end, feeding parsed records to `visit` newest-first.
///
/// This is the read-path walker: it parses every line it visits. A parse failure in the file's
/// last complete line is ignored as a crash mid-append; anywhere earlier it is
/// [`ArchiveError::Corrupt`] with the line's one-based number, counted by a forward scan over
/// the bytes before it. `visit` also receives the byte offset where its line starts.
pub(crate) fn walk_lines_backward<F>(path: &Path, visit: &mut F) -> Result<(), ArchiveError>
where
    F: FnMut(u64, LogRecord) -> Result<bool, ArchiveError>,
{
    let source = LogSource::open(path)?;
    walk_source_lines_backward(path, &source, visit)
}

/// Scans an opened log source backwards, parsing every complete line it visits.
fn walk_source_lines_backward<F>(
    path: &Path,
    source: &LogSource,
    visit: &mut F,
) -> Result<(), ArchiveError>
where
    F: FnMut(u64, LogRecord) -> Result<bool, ArchiveError>,
{
    let mut newest_line = true;
    source.for_each_tail_line(&mut |start, bytes| {
        let was_newest = newest_line;
        newest_line = false;
        let record = match serde_json::from_slice::<LogRecord>(bytes) {
            Ok(record) => record,
            Err(parse_error) => {
                if was_newest {
                    return Ok(true);
                }
                let line = source.count_newlines_before(start)? + 1;
                return Err(ArchiveError::Corrupt {
                    path: path.to_owned(),
                    line: line as usize,
                    reason: parse_error.to_string(),
                });
            }
        };
        visit(start, record)
    })
}

/// Counts the newline bytes before `start` by reading the file from the beginning in chunks.
///
/// Only used on error paths of the backwards scan, where a line's one-based number cannot be
/// derived from the tail chunks alone.
fn count_file_newlines_before(path: &Path, start: u64) -> Result<u64, ArchiveError> {
    let mut file = fs::File::open(path).map_err(|source| ArchiveError::Io {
        path: path.to_owned(),
        source,
    })?;
    file.seek(SeekFrom::Start(0))
        .map_err(|source| ArchiveError::Io {
            path: path.to_owned(),
            source,
        })?;
    let mut buffer = vec![0u8; READ_CHUNK];
    let mut counted = 0u64;
    let mut remaining = start;
    while remaining > 0 {
        let read_len = remaining.min(READ_CHUNK as u64) as usize;
        file.read_exact(&mut buffer[..read_len])
            .map_err(|source| ArchiveError::Io {
                path: path.to_owned(),
                source,
            })?;
        counted += buffer[..read_len]
            .iter()
            .filter(|&&byte| byte == b'\n')
            .count() as u64;
        remaining -= read_len as u64;
    }
    Ok(counted)
}

/// The log's tail state as seen by an append.
struct TailState {
    /// Byte offset just past the newest complete line that parses; a torn tail or crash debris
    /// after it is truncated by the next append.
    valid_end: u64,
    /// The sequence of the newest Entry, or `None` when the log has none — including when
    /// crash debris sits between valid lines, in which case no sequence is assumed from the
    /// history below the debris and a fresh append expects sequence 0. The load path reports
    /// such debris as corruption.
    last_sequence: Option<u64>,
}

/// Finds the append point and the last Entry sequence by scanning the log's tail backwards.
///
/// This is the fresh-append path's only look at the log: it reads chunks from the end and
/// stops at the newest Entry, so its cost does not grow with the conversation's history.
/// Complete lines are visited newest-first; the first line that parses fixes `valid_end`, and
/// the first Entry fixes `last_sequence`. Unparsable lines are skipped while nothing valid has
/// been seen (they are crash debris at the file's end, truncated by the append); below valid
/// history the scan stops, because sequences across unseen debris cannot be trusted.
fn tail_state_in(source: &LogSource) -> Result<TailState, ArchiveError> {
    let mut state = TailState {
        valid_end: 0,
        last_sequence: None,
    };
    let mut newest_line = true;
    source.for_each_tail_line(&mut |start, bytes| {
        let was_newest = newest_line;
        newest_line = false;
        match serde_json::from_slice::<LogRecord>(bytes) {
            Ok(record) => {
                if state.valid_end == 0 {
                    state.valid_end = start + bytes.len() as u64 + 1;
                }
                if let LogRecord::Entry { entry } = record {
                    state.last_sequence = Some(entry.meta().sequence());
                    return Ok(false);
                }
                // A Run or unknown record; the newest Entry lies further down.
                Ok(true)
            }
            Err(_) => {
                if !was_newest && state.valid_end != 0 {
                    // Debris between valid lines: history below it is unverifiable without a
                    // full parse, so no sequence is assumed from it.
                    return Ok(false);
                }
                // Crash debris at the file's end (or before any valid line): skip it; the
                // append truncates everything above `valid_end`.
                Ok(true)
            }
        }
    })?;
    Ok(state)
}

/// Searches the log backwards for the Entry stored at `sequence`.
///
/// This is the replay path's look at the log: it scans from the end and stops at the record
/// itself or at the first Entry below it, so a replay near the tail touches only the log's
/// last few lines. Unparsable lines are skipped, so a record below crash debris is still
/// found; the exact-line comparison on the found record keeps that safe. Returns the line's
/// start offset, its exact bytes and its parsed record when found.
fn find_stored_entry(
    source: &LogSource,
    sequence: u64,
) -> Result<Option<(u64, Vec<u8>, LogRecord)>, ArchiveError> {
    let mut found = None;
    source.for_each_tail_line(&mut |start, bytes| {
        match serde_json::from_slice::<LogRecord>(bytes) {
            Ok(record) if matches!(record, LogRecord::Entry { .. }) => {
                let LogRecord::Entry { entry } = &record else {
                    unreachable!("guarded by the match arm above");
                };
                let stored_sequence = entry.meta().sequence();
                if stored_sequence == sequence {
                    found = Some((start, bytes.to_vec(), record));
                    return Ok(false);
                }
                // Below the requested sequence no record can hold it.
                Ok(stored_sequence > sequence)
            }
            // Runs and unknown records never hold an entry sequence; debris is skipped.
            _ => Ok(true),
        }
    })?;
    Ok(found)
}

/// Appends one Entry record if the log has no conflicting content.
///
/// The checks run in this order, so a replay of an already stored entry is recognized as
/// idempotent before any sequence rule can reject it:
///
/// 1. A sequence at or below the log's next position is a replay or a conflict. The record
///    stored at that sequence is compared: the same serialized line is idempotent (no write),
///    different content is [`ArchiveError::ConflictingAppend`]. If no record holds the
///    sequence, it is stale: [`ArchiveError::SequenceOutOfOrder`].
/// 2. A sequence ahead of the log's next position is a gap: [`ArchiveError::SequenceOutOfOrder`].
/// 3. Otherwise the sequence is exactly the next free one: a fresh append. The log's tail is
///    scanned for the append point and the last sequence, and the record is written there.
///
/// The fresh path does not rescan the log for duplicate ids: ids of new entries are assumed
/// unique by the caller, and a duplicate id is reported as [`ArchiveError::Corrupt`] by
/// [`load`]'s `validate_lines`. Appends also do not validate the whole log; a corrupt middle
/// line is reported by reads, not by appends.
pub(crate) fn append_entry(
    path: &Path,
    id: &EntryId,
    sequence: u64,
    line: &str,
) -> Result<(), ArchiveError> {
    rehydrate_if_compressed(path)?;
    // After rehydration only the plaintext file (or nothing) remains; the plaintext tail scan
    // keeps the fresh-append path O(1) in the length of the log.
    let source = LogSource::File {
        path: path.to_owned(),
    };
    let tail = tail_state_in(&source)?;
    let expected = tail.last_sequence.map_or(0, |last| last + 1);
    if sequence > expected {
        // Ahead of the next position: a gap, always out of order.
        return Err(ArchiveError::SequenceOutOfOrder {
            path: path.to_owned(),
            expected,
            actual: sequence,
        });
    }
    if sequence < expected {
        // An existing sequence can only be an idempotent replay (same record) or a conflict;
        // find the record already stored at that sequence, usually near the tail.
        let Some((start, stored, record)) = find_stored_entry(&source, sequence)? else {
            // No record holds that sequence; it is below the log's next position and stale.
            return Err(ArchiveError::SequenceOutOfOrder {
                path: path.to_owned(),
                expected,
                actual: sequence,
            });
        };
        return if same_record(&record, &stored, line) {
            Ok(())
        } else {
            let number = source.count_newlines_before(start)? as usize + 1;
            let reason = if matches!(&record, LogRecord::Entry { entry } if entry.meta().id() == id)
            {
                format!("entry `{id}` already exists with different content")
            } else {
                format!("sequence {sequence} already holds a different record")
            };
            Err(ArchiveError::ConflictingAppend {
                path: path.to_owned(),
                line: number,
                reason,
            })
        };
    }
    // The happy path: the next free sequence. It cannot collide with an existing sequence and
    // the log is not scanned for duplicate ids, so nothing but the tail is read.
    write_line(path, tail.valid_end, line)
}

/// Appends one Run record if the log does not already hold that Run with different content.
///
/// Runs are recorded rarely, so their duplicate check may scan the whole log for the Run's id.
pub(crate) fn append_run(path: &Path, id: &RunId, line: &str) -> Result<(), ArchiveError> {
    rehydrate_if_compressed(path)?;
    let bytes = read_file(path)?;
    if let Some((number, stored, record)) = first_candidate(
        &bytes,
        &id_needle(id.as_str()),
        &|record| matches!(record, LogRecord::Run { run } if run.id() == id),
    ) {
        return if same_record(&record, &stored, line) {
            Ok(())
        } else {
            Err(ArchiveError::ConflictingAppend {
                path: path.to_owned(),
                line: number,
                reason: format!("run `{id}` already exists with different content"),
            })
        };
    }
    let source = LogSource::File {
        path: path.to_owned(),
    };
    let tail = tail_state_in(&source)?;
    write_line(path, tail.valid_end, line)
}

/// Truncates a torn tail and appends one record line, flushed to the OS.
fn write_line(path: &Path, valid_end: u64, line: &str) -> Result<(), ArchiveError> {
    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(|source| ArchiveError::Io {
            path: path.to_owned(),
            source,
        })?;
    let length = file
        .metadata()
        .map_err(|source| ArchiveError::Io {
            path: path.to_owned(),
            source,
        })?
        .len();
    if length > valid_end {
        // Repair the torn tail before writing so the log returns to valid JSONL.
        file.set_len(valid_end).map_err(|source| ArchiveError::Io {
            path: path.to_owned(),
            source,
        })?;
    }
    file.seek(SeekFrom::Start(valid_end))
        .map_err(|source| ArchiveError::Io {
            path: path.to_owned(),
            source,
        })?;
    let mut record = String::with_capacity(line.len() + 1);
    record.push_str(line);
    record.push('\n');
    file.write_all(record.as_bytes())
        .map_err(|source| ArchiveError::Io {
            path: path.to_owned(),
            source,
        })?;
    file.flush().map_err(|source| ArchiveError::Io {
        path: path.to_owned(),
        source,
    })
}

/// Collects every Entry with a sequence of at least `from_seq`, in ascending sequence order.
///
/// The backwards walk stops as soon as it passes an Entry with a sequence below `from_seq`, so
/// a tail read does not parse the log's earlier history. A `from_seq` beyond the last entry
/// returns an empty vector; `from_seq == 0` returns all entries. The entries the walk did visit
/// are validated to have contiguous sequences in file order, so a gap or a repeated sequence
/// among them is [`ArchiveError::Corrupt`] naming the offending entry's line.
pub(crate) fn entries_from(path: &Path, from_seq: u64) -> Result<Vec<Entry>, ArchiveError> {
    let source = LogSource::open(path)?;
    let mut collected: Vec<(u64, Entry)> = Vec::new();
    walk_source_lines_backward(path, &source, &mut |start, record| match record {
        LogRecord::Entry { entry } => {
            if entry.meta().sequence() < from_seq {
                Ok(false)
            } else {
                collected.push((start, entry));
                Ok(true)
            }
        }
        _ => Ok(true),
    })?;
    // The walk visited lines newest-first; reverse into file order before validating.
    collected.reverse();
    for window in collected.windows(2) {
        let expected = window[0].1.meta().sequence() + 1;
        let actual = window[1].1.meta().sequence();
        if actual != expected {
            let line = source.count_newlines_before(window[1].0)? + 1;
            return Err(ArchiveError::Corrupt {
                path: path.to_owned(),
                line: line as usize,
                reason: format!(
                    "entry sequence {actual} does not follow the previous entries; expected {expected}"
                ),
            });
        }
    }
    Ok(collected.into_iter().map(|(_, entry)| entry).collect())
}

/// Returns the sequence of the log's last Entry in file order, or `None` for an empty log.
pub(crate) fn last_sequence(path: &Path) -> Result<Option<u64>, ArchiveError> {
    let mut last = None;
    walk_lines_backward(path, &mut |_, record| match record {
        LogRecord::Entry { entry } => {
            last = Some(entry.meta().sequence());
            Ok(false)
        }
        _ => Ok(true),
    })?;
    Ok(last)
}
