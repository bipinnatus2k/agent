//! Blocking implementations of the file operations, confined to a [`ConfinedRoot`].

use std::{
    fs, io,
    path::{Path, PathBuf},
};

use crate::{
    error::HandError,
    file::{
        DirEntry, DirListing, EditFileRequest, EditOutcome, EntryKind, FileContent, ImageContent,
        ListDirRequest, ReadFileRequest, ReadImageRequest, WriteFileRequest, WriteOutcome,
        image_mime_type,
    },
    path::ConfinedRoot,
};

/// Reads a text file, optionally restricted to a line range.
pub(crate) fn read_file(
    root: &ConfinedRoot,
    request: &ReadFileRequest,
) -> Result<FileContent, HandError> {
    let path = root.resolve(&request.path)?;
    require_file(&path)?;
    let bytes = fs::read(&path).map_err(|source| io_error(&path, source))?;
    let total_bytes = bytes.len() as u64;
    let text = String::from_utf8(bytes).map_err(|_| HandError::NotUtf8 { path: path.clone() })?;

    // `split_inclusive` treats a missing final newline as its own line and keeps every line's
    // terminator, so the numbering matches what a text editor shows and ranges concatenate back
    // to the original bytes.
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let total_lines = lines.len() as u64;

    let Some(range) = request.lines else {
        return Ok(FileContent {
            path,
            text,
            total_lines,
            total_bytes,
            whole_file: true,
        });
    };

    if range.start == 0 || range.end.is_some_and(|end| end < range.start) {
        return Err(HandError::InvalidLineRange {
            start: range.start,
            end: range.end,
        });
    }
    if range.start > total_lines {
        return Err(HandError::LineRangeOutOfBounds {
            path,
            start: range.start,
            end: range.end,
            total_lines,
        });
    }

    let last = range.end.unwrap_or(total_lines).min(total_lines);
    let first_index = (range.start - 1) as usize;
    let last_index = last as usize;
    let selected = lines
        .get(first_index..last_index)
        .unwrap_or_default()
        .concat();
    Ok(FileContent {
        path,
        text: selected,
        total_lines,
        total_bytes,
        whole_file: range.start == 1 && last == total_lines,
    })
}

/// Reads an image file and guesses its MIME type from the extension.
pub(crate) fn read_image(
    root: &ConfinedRoot,
    request: &ReadImageRequest,
) -> Result<ImageContent, HandError> {
    let path = root.resolve(&request.path)?;
    require_file(&path)?;
    let bytes = fs::read(&path).map_err(|source| io_error(&path, source))?;
    let mime_type = image_mime_type(&path).to_owned();
    Ok(ImageContent {
        path,
        mime_type,
        bytes,
    })
}

/// Writes a whole text file, creating parent directories when asked to.
pub(crate) fn write_file(
    root: &ConfinedRoot,
    request: &WriteFileRequest,
) -> Result<WriteOutcome, HandError> {
    let path = root.resolve(&request.path)?;
    let existed = path.exists();

    let mut created_dirs = Vec::new();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        if request.create_parents {
            created_dirs = create_dir_all_tracked(parent)?;
        } else if !parent.is_dir() {
            return Err(io_error(
                parent,
                io::Error::new(io::ErrorKind::NotFound, "parent directory is missing"),
            ));
        }
    }

    fs::write(&path, request.contents.as_bytes()).map_err(|source| io_error(&path, source))?;
    Ok(WriteOutcome {
        path,
        bytes_written: request.contents.len() as u64,
        created: !existed,
        created_dirs,
    })
}

/// Edits a file by exact-string replacement.
///
/// The file is left untouched when the old string is missing or ambiguous.
pub(crate) fn edit_file(
    root: &ConfinedRoot,
    request: &EditFileRequest,
) -> Result<EditOutcome, HandError> {
    let path = root.resolve(&request.path)?;
    require_file(&path)?;

    if request.old.is_empty() {
        return Err(HandError::InvalidEdit {
            reason: "the old string is empty, so it matches everywhere",
        });
    }
    if request.old == request.new {
        return Err(HandError::InvalidEdit {
            reason: "the old and new strings are identical",
        });
    }

    let bytes = fs::read(&path).map_err(|source| io_error(&path, source))?;
    let text = String::from_utf8(bytes).map_err(|_| HandError::NotUtf8 { path: path.clone() })?;

    let occurrences = text.matches(request.old.as_str()).count();
    if occurrences == 0 {
        return Err(HandError::EditNotFound { path });
    }
    if occurrences > 1 && !request.replace_all {
        return Err(HandError::EditAmbiguous { path, occurrences });
    }

    let (updated, replacements) = if request.replace_all {
        (
            text.replace(request.old.as_str(), &request.new),
            occurrences,
        )
    } else {
        (text.replacen(request.old.as_str(), &request.new, 1), 1)
    };
    fs::write(&path, updated.as_bytes()).map_err(|source| io_error(&path, source))?;
    Ok(EditOutcome { path, replacements })
}

/// Lists one directory, sorted by name.
pub(crate) fn list_dir(
    root: &ConfinedRoot,
    request: &ListDirRequest,
) -> Result<DirListing, HandError> {
    let path = root.resolve(&request.path)?;
    let metadata = fs::metadata(&path).map_err(|source| match source.kind() {
        io::ErrorKind::NotFound => HandError::NotFound { path: path.clone() },
        _ => io_error(&path, source),
    })?;
    if !metadata.is_dir() {
        return Err(HandError::NotADirectory { path });
    }

    let mut entries = Vec::new();
    for entry in fs::read_dir(&path).map_err(|source| io_error(&path, source))? {
        let entry = entry.map_err(|source| io_error(&path, source))?;
        let entry_path = entry.path();
        let file_type = entry
            .file_type()
            .map_err(|source| io_error(&entry_path, source))?;
        let kind = if file_type.is_symlink() {
            EntryKind::Symlink
        } else if file_type.is_file() {
            EntryKind::File
        } else if file_type.is_dir() {
            EntryKind::Dir
        } else {
            EntryKind::Other
        };
        let size = if file_type.is_file() {
            entry.metadata().ok().map(|metadata| metadata.len())
        } else {
            None
        };
        entries.push(DirEntry {
            name: entry.file_name().to_string_lossy().into_owned(),
            kind,
            size,
        });
    }
    entries.sort_by(|left, right| left.name.cmp(&right.name));
    Ok(DirListing { path, entries })
}

/// Fails with [`HandError::NotFound`] or [`HandError::NotAFile`] unless the path is a file.
fn require_file(path: &Path) -> Result<(), HandError> {
    let metadata = fs::metadata(path).map_err(|source| match source.kind() {
        io::ErrorKind::NotFound => HandError::NotFound {
            path: path.to_path_buf(),
        },
        _ => io_error(path, source),
    })?;
    if metadata.is_file() {
        Ok(())
    } else {
        Err(HandError::NotAFile {
            path: path.to_path_buf(),
        })
    }
}

/// Creates `directory` and any missing ancestors, returning the ones this call created.
fn create_dir_all_tracked(directory: &Path) -> Result<Vec<PathBuf>, HandError> {
    if directory.is_dir() {
        return Ok(Vec::new());
    }

    let mut missing = Vec::new();
    let mut current = Some(directory);
    while let Some(candidate) = current {
        if candidate.as_os_str().is_empty() || candidate.is_dir() {
            break;
        }
        missing.push(candidate.to_path_buf());
        current = candidate.parent();
    }

    fs::create_dir_all(directory).map_err(|source| io_error(directory, source))?;
    missing.reverse();
    Ok(missing)
}

/// A path-scoped i/o error.
pub(crate) fn io_error(path: &Path, source: io::Error) -> HandError {
    HandError::Io {
        path: path.to_path_buf(),
        source,
    }
}
