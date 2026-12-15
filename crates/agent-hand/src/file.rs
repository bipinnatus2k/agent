use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// A 1-based, inclusive range of lines in a text file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LineRange {
    /// First line to return, 1-based.
    pub start: u64,
    /// Last line to return, 1-based and inclusive. `None` means through the end of the file.
    pub end: Option<u64>,
}

impl LineRange {
    /// Lines `start..=end`, 1-based and inclusive.
    pub fn new(start: u64, end: u64) -> Self {
        Self {
            start,
            end: Some(end),
        }
    }

    /// Lines from `start` through the end of the file.
    pub fn from(start: u64) -> Self {
        Self { start, end: None }
    }
}

/// A request to read a text file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadFileRequest {
    /// Path relative to the hand's root, or absolute inside it.
    pub path: PathBuf,
    /// Restrict the read to these lines. `None` reads the whole file.
    pub lines: Option<LineRange>,
}

/// The text of a file, possibly restricted to a line range.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileContent {
    /// The resolved path.
    pub path: PathBuf,
    /// The requested lines, each ending in `\n` except possibly the last line of the file.
    pub text: String,
    /// Total number of lines in the file, whether or not they were returned.
    pub total_lines: u64,
    /// Total size of the file in bytes.
    pub total_bytes: u64,
    /// Whether the returned text covers the whole file.
    pub whole_file: bool,
}

/// A request to write a whole text file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WriteFileRequest {
    /// Path relative to the hand's root, or absolute inside it.
    pub path: PathBuf,
    /// The complete new contents.
    pub contents: String,
    /// Create parent directories when they are missing. Otherwise a missing parent is an error.
    pub create_parents: bool,
}

/// What a successful write did.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WriteOutcome {
    /// The resolved path.
    pub path: PathBuf,
    /// Bytes written.
    pub bytes_written: u64,
    /// Whether the file did not exist before.
    pub created: bool,
    /// Parent directories that this call created, from outermost to innermost.
    pub created_dirs: Vec<PathBuf>,
}

/// A request to edit a file by exact-string replacement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EditFileRequest {
    /// Path relative to the hand's root, or absolute inside it.
    pub path: PathBuf,
    /// The exact text to find. Must occur, and by default must occur exactly once.
    pub old: String,
    /// What to put in its place.
    pub new: String,
    /// Replace every occurrence instead of requiring exactly one.
    pub replace_all: bool,
}

/// What a successful edit did.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EditOutcome {
    /// The resolved path.
    pub path: PathBuf,
    /// How many occurrences were replaced.
    pub replacements: usize,
}

/// A request to read an image file for a vision-capable model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadImageRequest {
    /// Path relative to the hand's root, or absolute inside it.
    pub path: PathBuf,
}

/// The bytes of an image and a guessed MIME type.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageContent {
    /// The resolved path.
    pub path: PathBuf,
    /// A MIME type guessed from the file extension, e.g. `image/png`.
    pub mime_type: String,
    /// The file's bytes.
    pub bytes: Vec<u8>,
}

/// What sort of directory entry a [`DirEntry`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntryKind {
    /// A regular file.
    File,
    /// A directory.
    Dir,
    /// A symbolic link. Not followed.
    Symlink,
    /// Something else, such as a device or a socket.
    Other,
}

/// One entry of a directory listing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirEntry {
    /// The file name, without any directory.
    pub name: String,
    /// What sort of entry it is.
    pub kind: EntryKind,
    /// Size in bytes for regular files.
    pub size: Option<u64>,
}

/// A request to list a directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListDirRequest {
    /// Path relative to the hand's root, or absolute inside it.
    pub path: PathBuf,
}

/// The contents of one directory, sorted by name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirListing {
    /// The resolved path.
    pub path: PathBuf,
    /// Entries, sorted by name. Hidden entries are included.
    pub entries: Vec<DirEntry>,
}

/// Guesses an image MIME type from a path's extension.
///
/// Extension-based only: the bytes are never inspected. Returns
/// `application/octet-stream` when the extension is missing or not a known image type.
pub fn image_mime_type(path: &std::path::Path) -> &'static str {
    let Some(extension) = path.extension().and_then(|extension| extension.to_str()) else {
        return "application/octet-stream";
    };
    match extension.to_ascii_lowercase().as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "bmp" => "image/bmp",
        "tif" | "tiff" => "image/tiff",
        "ico" => "image/x-icon",
        "svg" => "image/svg+xml",
        "avif" => "image/avif",
        "heic" => "image/heic",
        _ => "application/octet-stream",
    }
}
