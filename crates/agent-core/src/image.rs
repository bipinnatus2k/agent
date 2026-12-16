//! References to images a tool returned.
//!
//! Image bytes live in the archive, never in the Transcript. A tool result carries [`ImageRef`]
//! values next to its text, so a vision-capable model can be told that an image exists without
//! the Transcript growing by the image payload. This is the same split the external
//! [`ToolOutput`](crate::ToolOutput) already uses: the Entry keeps a short description and a
//! reference, while the caller stores the full payload.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ids::OutputRef;

/// A reference to an image a tool returned. The bytes live in the archive; the Transcript stores only this.
///
/// [`ImageRef::new`] validates the mime type, but derived deserialization deliberately does not:
/// a stored Entry written by another version or edited by hand can then be rejected by
/// [`Transcript::append`](crate::Transcript::append) or
/// [`Transcript::validate`](crate::Transcript::validate) with a clear
/// [`TranscriptError`](crate::TranscriptError) instead of failing inside JSON parsing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ImageRef {
    reference: OutputRef,
    mime_type: String,
    original_bytes: usize,
}

/// An error raised when an image reference has a malformed mime type.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ImageRefError {
    /// The mime type is empty.
    #[error("an image mime type cannot be empty")]
    EmptyMimeType,
    /// The mime type is not shaped like `type/subtype`.
    #[error("`{0}` is not a valid mime type; expected `type/subtype`")]
    InvalidMimeType(String),
}

impl ImageRef {
    /// Creates a reference to image bytes stored in the archive.
    ///
    /// `reference` names the stored bytes, `mime_type` is the image's media type such as
    /// `image/png`, and `original_bytes` is the payload size before archiving.
    ///
    /// # Errors
    ///
    /// Returns [`ImageRefError::EmptyMimeType`] for an empty mime type, and
    /// [`ImageRefError::InvalidMimeType`] when it does not look like `type/subtype`.
    pub fn new(
        reference: OutputRef,
        mime_type: impl Into<String>,
        original_bytes: usize,
    ) -> Result<Self, ImageRefError> {
        let mime_type = mime_type.into();
        validate_mime_type(&mime_type)?;
        Ok(Self {
            reference,
            mime_type,
            original_bytes,
        })
    }

    /// Returns the archive reference that names the stored image bytes.
    pub fn reference(&self) -> &OutputRef {
        &self.reference
    }

    /// Returns the image mime type, for example `image/png`.
    pub fn mime_type(&self) -> &str {
        &self.mime_type
    }

    /// Returns the image size in bytes before it was stored in the archive.
    pub fn original_bytes(&self) -> usize {
        self.original_bytes
    }

    /// Rechecks the mime type of this reference.
    ///
    /// Constructors validate, but a reference loaded from persisted JSON may not have been
    /// constructed by this version, so callers that accept stored data can validate again.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`ImageRef::new`].
    pub fn validate(&self) -> Result<(), ImageRefError> {
        validate_mime_type(&self.mime_type)
    }
}

fn validate_mime_type(mime_type: &str) -> Result<(), ImageRefError> {
    if mime_type.is_empty() {
        return Err(ImageRefError::EmptyMimeType);
    }
    let mut segments = mime_type.split('/');
    let well_formed = match (segments.next(), segments.next(), segments.next()) {
        (Some(main), Some(subtype), None) => {
            !main.is_empty()
                && !subtype.is_empty()
                && main.chars().all(is_token_char)
                && subtype.chars().all(is_token_char)
        }
        _ => false,
    };
    if well_formed {
        Ok(())
    } else {
        Err(ImageRefError::InvalidMimeType(mime_type.to_owned()))
    }
}

/// Accepts the RFC 6838 restricted-name characters used by registered media types.
fn is_token_char(value: char) -> bool {
    value.is_ascii_alphanumeric()
        || matches!(value, '!' | '#' | '$' | '&' | '^' | '_' | '.' | '+' | '-')
}
