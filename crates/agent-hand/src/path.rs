//! Lexical path confinement.
//!
//! Every file operation resolves its path against the hand's root and refuses to leave it. The
//! check is lexical: `..` is resolved by popping components, so `sub/../file.txt` is allowed and
//! `../file.txt` is refused. Symlinks are followed when the file is opened, so a symlink inside
//! the root can point outside it; see the crate docs for why that is acceptable here.

use std::{
    fs, io,
    path::{Component, Path, PathBuf},
};

use crate::error::HandError;

/// A root directory that file operations are confined to.
#[derive(Debug, Clone)]
pub(crate) struct ConfinedRoot {
    root: PathBuf,
}

impl ConfinedRoot {
    /// Wraps `root`, canonicalizing it so later comparisons are apples to apples.
    pub(crate) fn new(root: impl Into<PathBuf>) -> Result<Self, HandError> {
        let requested = root.into();
        let canonical = dunce::canonicalize(&requested).map_err(|source| HandError::Root {
            path: requested.clone(),
            source,
        })?;
        // Store the plain form (`C:\dir`, not `\\?\C:\dir`), so that a caller's absolute paths
        // in either form compare equal to it.
        let root = dunce::simplified(&canonical).to_path_buf();
        let metadata = fs::metadata(&root).map_err(|source| HandError::Root {
            path: root.clone(),
            source,
        })?;
        if !metadata.is_dir() {
            return Err(HandError::Root {
                path: root,
                source: io::Error::new(io::ErrorKind::NotADirectory, "not a directory"),
            });
        }
        Ok(Self { root })
    }

    /// The canonical root.
    pub(crate) fn root(&self) -> &Path {
        &self.root
    }

    /// Resolves `requested` against the root and refuses it if the result leaves the root.
    ///
    /// Absolute paths are allowed as long as they land inside the root; relative paths are
    /// joined to the root. `..` and `.` are resolved lexically before the comparison, and the
    /// comparison is case-insensitive on Windows.
    pub(crate) fn resolve(&self, requested: &Path) -> Result<PathBuf, HandError> {
        if requested.as_os_str().is_empty() {
            return Err(HandError::InvalidPath {
                path: requested.to_path_buf(),
                reason: "path is empty",
            });
        }
        if !requested.is_absolute() && has_prefix(requested) {
            return Err(HandError::InvalidPath {
                path: requested.to_path_buf(),
                reason: "drive-relative paths are ambiguous; use an absolute or root-relative path",
            });
        }

        let resolved = if requested.is_absolute() {
            let plain = dunce::simplified(requested);
            normalize(plain).ok_or_else(|| HandError::InvalidPath {
                path: requested.to_path_buf(),
                reason: "path climbs above its own root",
            })?
        } else {
            self.join_under_root(requested)?
        };

        if self.contains(&resolved) {
            Ok(resolved)
        } else {
            // The requested path may spell the root differently while still naming a location
            // inside it: a Windows 8.3 short name such as `RUNNER~1` for `runneradmin`, or a
            // symlink or junction. The lexical check cannot see through those, so ask the
            // filesystem where the longest existing ancestor really is and check again.
            match canonicalize_through_existing(&resolved) {
                Some(canonical) if self.contains(&canonical) => Ok(canonical),
                _ => Err(HandError::PathEscapesRoot {
                    root: self.root.clone(),
                    requested: requested.to_path_buf(),
                }),
            }
        }
    }

    /// Joins a relative path to the root, resolving `..` and refusing to climb past the root.
    fn join_under_root(&self, requested: &Path) -> Result<PathBuf, HandError> {
        let mut resolved = self.root.clone();
        let base_depth = self.root.components().count();
        let mut depth = base_depth;
        for component in requested.components() {
            match component {
                Component::Prefix(_) | Component::RootDir => {
                    return Err(HandError::InvalidPath {
                        path: requested.to_path_buf(),
                        reason: "path is not relative",
                    });
                }
                Component::CurDir => {}
                Component::ParentDir => {
                    if depth <= base_depth {
                        return Err(HandError::PathEscapesRoot {
                            root: self.root.clone(),
                            requested: requested.to_path_buf(),
                        });
                    }
                    resolved.pop();
                    depth -= 1;
                }
                Component::Normal(part) => {
                    resolved.push(part);
                    depth += 1;
                }
            }
        }
        Ok(resolved)
    }

    /// Whether `candidate` is the root or inside it.
    fn contains(&self, candidate: &Path) -> bool {
        path_starts_with(candidate, &self.root)
    }
}

/// Whether the path starts with a Windows prefix such as a drive letter or a UNC share.
#[cfg(windows)]
fn has_prefix(path: &Path) -> bool {
    path.components()
        .any(|component| matches!(component, Component::Prefix(_)))
}

/// Only Windows has path prefixes.
#[cfg(not(windows))]
fn has_prefix(_path: &Path) -> bool {
    false
}

/// Resolves `.` and `..` lexically. Returns `None` if `..` would climb above the path's own
/// prefix (its root, drive or UNC share).
fn normalize(path: &Path) -> Option<PathBuf> {
    let mut normalized = PathBuf::new();
    let mut depth = 0usize;
    for component in path.components() {
        match component {
            Component::Prefix(_) | Component::RootDir => normalized.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if depth == 0 {
                    return None;
                }
                normalized.pop();
                depth -= 1;
            }
            Component::Normal(part) => {
                normalized.push(part);
                depth += 1;
            }
        }
    }
    Some(normalized)
}

/// Canonicalizes the longest existing ancestor of `path` and re-attaches the part that does not
/// exist yet, so a write to a not-yet-created file can be checked too.
///
/// Returns `None` when no ancestor exists (for example a path on a drive that is not mounted).
fn canonicalize_through_existing(path: &Path) -> Option<PathBuf> {
    let mut tail = Vec::new();
    let mut current = path.to_path_buf();
    loop {
        if let Ok(canonical) = dunce::canonicalize(&current) {
            let mut resolved = dunce::simplified(&canonical).to_path_buf();
            for part in tail.iter().rev() {
                resolved.push(part);
            }
            return Some(resolved);
        }
        tail.push(current.file_name()?.to_os_string());
        if !current.pop() {
            return None;
        }
    }
}

/// `Path::starts_with` that compares case-insensitively on Windows.
fn path_starts_with(path: &Path, base: &Path) -> bool {
    let mut path_components = path.components();
    for base_component in base.components() {
        let Some(path_component) = path_components.next() else {
            return false;
        };
        if !component_eq(&path_component, &base_component) {
            return false;
        }
    }
    true
}

/// Case-insensitive component comparison on Windows, exact on other platforms.
fn component_eq(left: &Component<'_>, right: &Component<'_>) -> bool {
    #[cfg(windows)]
    {
        let left = left.as_os_str().to_string_lossy().to_lowercase();
        let right = right.as_os_str().to_string_lossy().to_lowercase();
        left == right
    }
    #[cfg(not(windows))]
    {
        left == right
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_resolves_dot_and_dotdot() {
        assert_eq!(
            normalize(Path::new("a/b/../c/./d")),
            Some(PathBuf::from("a/c/d"))
        );
        assert_eq!(normalize(Path::new("a/../..")), None);
    }

    #[cfg(unix)]
    #[test]
    fn normalize_absolute_unix() {
        assert_eq!(
            normalize(Path::new("/a/b/../c")),
            Some(PathBuf::from("/a/c"))
        );
        assert_eq!(normalize(Path::new("/..")), None);
    }

    #[cfg(windows)]
    #[test]
    fn normalize_absolute_windows() {
        assert_eq!(
            normalize(Path::new(r"C:\a\b\..\c")),
            Some(PathBuf::from(r"C:\a\c"))
        );
        assert_eq!(normalize(Path::new(r"C:\..")), None);
    }
}
