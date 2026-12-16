//! Resolving image references the Transcript carries to the bytes stored in the archive.
//!
//! The Transcript stores only [`agent_core::ImageRef`] values, never image bytes, and this crate
//! does not know how the archive is laid out. The caller therefore supplies the bytes through an
//! [`ImageResolver`] when a request is built.

use agent_core::OutputRef;

/// Supplies the bytes for an image the Transcript refers to.
///
/// The runtime implements this against its archive. Returning `None` means the image is missing.
pub trait ImageResolver {
    /// Returns the stored bytes behind `reference`, or `None` when the image is missing.
    fn resolve(&self, reference: &OutputRef) -> Option<Vec<u8>>;
}

impl<F> ImageResolver for F
where
    F: Fn(&OutputRef) -> Option<Vec<u8>>,
{
    fn resolve(&self, reference: &OutputRef) -> Option<Vec<u8>> {
        self(reference)
    }
}

/// An [`ImageResolver`] that never finds an image.
///
/// [`crate::build_request`] uses this because its signature takes no resolver: every image a
/// tool result refers to is described in the message text as unavailable rather than sent.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NoImages;

impl ImageResolver for NoImages {
    fn resolve(&self, _reference: &OutputRef) -> Option<Vec<u8>> {
        None
    }
}
