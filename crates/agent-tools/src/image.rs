//! The extension rule that decides whether `read` returns text or an image.
//!
//! The rule is extension-based and case-insensitive. It is deliberately not based on the file's
//! contents: the Tool must choose the right [`HandWork`](agent_plugin::HandWork) before it has
//! seen the bytes, and a path's extension is the only information it has.

/// Returns the media type for an image path, or `None` when the path is not an image.
///
/// The extension is matched on the last path component and compared case-insensitively. Both `/`
/// and `\` are treated as separators, because the path is interpreted by the Hand and the Hand may
/// run on a different platform from the Brain.
///
/// A path without an extension, with a trailing dot, or whose file name begins with the only dot
/// (`.png`) is not an image.
pub(crate) fn image_mime_type(path: &str) -> Option<&'static str> {
    let file_name = path.rsplit(['/', '\\']).next().unwrap_or(path);
    let (stem, extension) = file_name.rsplit_once('.')?;
    if stem.is_empty() || extension.is_empty() {
        return None;
    }
    match extension.to_ascii_lowercase().as_str() {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "gif" => Some("image/gif"),
        "webp" => Some("image/webp"),
        "bmp" => Some("image/bmp"),
        _ => None,
    }
}
