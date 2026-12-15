use std::{io, path::PathBuf};

use thiserror::Error;

/// Everything that a [`Hand`](crate::Hand) operation can fail with.
///
/// Failures are results, not crashes: a Hand tool reports them to the model and the Run
/// continues. Adapters that cross a process boundary should turn these into text before sending
/// them back.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum HandError {
    /// The hand's root directory is missing or is not a directory.
    #[error("hand root `{path}` is not usable: {source}")]
    Root {
        /// The root that was requested.
        path: PathBuf,
        /// Why it could not be used.
        #[source]
        source: io::Error,
    },

    /// A file operation was given a path that leaves the hand's root directory.
    #[error("path `{requested}` escapes the hand root `{root}`")]
    PathEscapesRoot {
        /// The hand's root directory.
        root: PathBuf,
        /// The path as the caller wrote it.
        requested: PathBuf,
    },

    /// A path cannot be interpreted at all (empty, or not absolute enough to place).
    #[error("invalid path `{path}`: {reason}")]
    InvalidPath {
        /// The path as the caller wrote it.
        path: PathBuf,
        /// Why it is invalid.
        reason: &'static str,
    },

    /// A file or directory that the request needs does not exist.
    #[error("`{path}` does not exist")]
    NotFound {
        /// The resolved path.
        path: PathBuf,
    },

    /// A file operation requiring a regular file was given something else.
    #[error("`{path}` is not a file")]
    NotAFile {
        /// The resolved path.
        path: PathBuf,
    },

    /// A directory listing was given something that is not a directory.
    #[error("`{path}` is not a directory")]
    NotADirectory {
        /// The resolved path.
        path: PathBuf,
    },

    /// Reading or writing failed.
    #[error("i/o error on `{path}`: {source}")]
    Io {
        /// The resolved path.
        path: PathBuf,
        /// The underlying error.
        #[source]
        source: io::Error,
    },

    /// A file that was asked for as text is not valid UTF-8.
    #[error("`{path}` is not valid UTF-8")]
    NotUtf8 {
        /// The resolved path.
        path: PathBuf,
    },

    /// A line range is malformed: the start is zero, or the end is before the start.
    #[error(
        "invalid line range starting at {start} with end {end:?}: start must be >= 1 and end >= start"
    )]
    InvalidLineRange {
        /// 1-based first line.
        start: u64,
        /// 1-based last line, inclusive.
        end: Option<u64>,
    },

    /// A line range starts after the last line of the file.
    #[error(
        "line range starting at {start} is past the end of `{path}`, which has {total_lines} lines"
    )]
    LineRangeOutOfBounds {
        /// The resolved path.
        path: PathBuf,
        /// 1-based first line of the requested range.
        start: u64,
        /// 1-based last line of the requested range.
        end: Option<u64>,
        /// Number of lines in the file.
        total_lines: u64,
    },

    /// An edit's old string does not occur in the file. The file was not modified.
    #[error("edit did not match any text in `{path}`")]
    EditNotFound {
        /// The resolved path.
        path: PathBuf,
    },

    /// An edit's old string occurs more than once. The file was not modified.
    #[error(
        "edit matched {occurrences} times in `{path}`; make the old string unique or replace every occurrence"
    )]
    EditAmbiguous {
        /// The resolved path.
        path: PathBuf,
        /// How many times the old string occurs.
        occurrences: usize,
    },

    /// An edit request is not usable as given.
    #[error("invalid edit request: {reason}")]
    InvalidEdit {
        /// Why the request cannot be applied.
        reason: &'static str,
    },

    /// An exec request is not usable as given.
    #[error("invalid exec request: {reason}")]
    InvalidExec {
        /// Why the request cannot be run.
        reason: &'static str,
    },

    /// No usable shell was found for a command line that needs one.
    #[error("no usable shell found for this command line")]
    NoShell,

    /// The process could not be started.
    #[error("could not start `{program}`: {source}")]
    Spawn {
        /// The program that was requested.
        program: String,
        /// Why it could not be started.
        #[source]
        source: io::Error,
    },

    /// A scripted reply was requested from a [`FakeHand`](crate::FakeHand) that has none left.
    #[error("the fake hand has no scripted reply for `{operation}`")]
    NotScripted {
        /// Which operation was called.
        operation: &'static str,
    },
}
