//! The seam itself.

use async_trait::async_trait;
use tokio_util::sync::CancellationToken;

use crate::error::HandError;
use crate::exec::{ExecOutput, ExecRequest};
use crate::file::{
    DirListing, EditFileRequest, EditOutcome, FileContent, ImageContent, ListDirRequest,
    ReadFileRequest, ReadImageRequest, WriteFileRequest, WriteOutcome,
};

/// Which kind of execution environment a [`Hand`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HandKind {
    /// A plain process on the machine the Brain runs on, confined to a root directory for file
    /// operations.
    Local,
    /// A scripted in-process test double.
    Fake,
}

/// A disposable execution environment for untrusted work.
///
/// The Brain hands work to a Hand; a Hand can be destroyed at any time without harming the Brain.
/// Implementations do the work in some other place than the Brain's durable state: a local
/// process ([`LocalHand`](crate::LocalHand)), a container, a remote host.
///
/// # Invariants
///
/// - File operations resolve their paths against the environment's root and refuse anything that
///   escapes it. `exec` is **not** confined this way; see [`Hand`] docs on [`ExecRequest`].
/// - [`exec`](Hand::exec) stops promptly and kills the process tree it started when the
///   cancellation token fires or the future is dropped.
/// - Implementations are `Send + Sync` and must be usable from any task.
///
/// Failures are values ([`HandError`]), not panics: a Hand tool's failure is shown to the model
/// and does not end the Run.
#[async_trait]
pub trait Hand: Send + Sync {
    /// Which kind of environment this is.
    fn kind(&self) -> HandKind;

    /// Runs one command.
    ///
    /// The returned future must stop promptly when the caller drops it or `cancel` fires, and
    /// must kill every process it started, not just the direct child.
    async fn exec(
        &self,
        request: ExecRequest,
        cancel: CancellationToken,
    ) -> Result<ExecOutput, HandError>;

    /// Reads a text file, optionally only a range of lines.
    async fn read_file(&self, request: ReadFileRequest) -> Result<FileContent, HandError>;

    /// Reads an image file, returning its bytes and a MIME type guessed from the extension.
    async fn read_image(&self, request: ReadImageRequest) -> Result<ImageContent, HandError>;

    /// Writes a whole text file, optionally creating parent directories.
    async fn write_file(&self, request: WriteFileRequest) -> Result<WriteOutcome, HandError>;

    /// Edits a file by exact-string replacement.
    ///
    /// Fails without modifying the file when the old string is absent, or when it occurs more
    /// than once and `replace_all` is false.
    async fn edit_file(&self, request: EditFileRequest) -> Result<EditOutcome, HandError>;

    /// Lists one directory.
    async fn list_dir(&self, request: ListDirRequest) -> Result<DirListing, HandError>;
}
