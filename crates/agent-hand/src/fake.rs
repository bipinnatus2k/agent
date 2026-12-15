//! A scripted, recording Hand for tests.

use std::{
    collections::VecDeque,
    sync::{Mutex, MutexGuard, PoisonError},
};

use async_trait::async_trait;
use tokio_util::sync::CancellationToken;

use crate::error::HandError;
use crate::exec::{ExecOutput, ExecRequest};
use crate::file::{
    DirListing, EditFileRequest, EditOutcome, FileContent, ImageContent, ListDirRequest,
    ReadFileRequest, ReadImageRequest, WriteFileRequest, WriteOutcome,
};
use crate::hand::{Hand, HandKind};

/// Which [`Hand`] operation a [`FakeHand`] was asked to perform.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FakeCall {
    /// [`Hand::exec`].
    Exec(ExecRequest),
    /// [`Hand::read_file`].
    ReadFile(ReadFileRequest),
    /// [`Hand::read_image`].
    ReadImage(ReadImageRequest),
    /// [`Hand::write_file`].
    WriteFile(WriteFileRequest),
    /// [`Hand::edit_file`].
    EditFile(EditFileRequest),
    /// [`Hand::list_dir`].
    ListDir(ListDirRequest),
}

impl FakeCall {
    /// The method name, for assertions and messages.
    pub fn operation(&self) -> &'static str {
        match self {
            Self::Exec(_) => "exec",
            Self::ReadFile(_) => "read_file",
            Self::ReadImage(_) => "read_image",
            Self::WriteFile(_) => "write_file",
            Self::EditFile(_) => "edit_file",
            Self::ListDir(_) => "list_dir",
        }
    }
}

/// A Hand that answers from a script and records what it was asked.
///
/// This is the test double other crates use to exercise Hand tools without touching a process or
/// a file. Each queued reply is handed out in order; once the queue is empty every call fails
/// with [`HandError::NotScripted`].
///
/// ```
/// use agent_hand::{ExecOutput, ExecRequest, FakeHand, Hand};
///
/// # async fn run() {
/// let hand = FakeHand::new();
/// hand.script_exec(Ok(ExecOutput::completed(0, "hi\n", "")));
///
/// let output = hand
///     .exec(ExecRequest::shell_line("echo hi"), Default::default())
///     .await
///     .unwrap();
/// assert_eq!(output.exit_code, Some(0));
/// assert_eq!(hand.calls().len(), 1);
/// # }
/// ```
///
/// Replies are typed per operation: an `exec` reply can only answer an `exec` call. A call whose
/// own queue is empty fails without consuming any other queue.
#[derive(Debug)]
pub struct FakeHand {
    kind: HandKind,
    calls: Mutex<Vec<FakeCall>>,
    exec: Mutex<VecDeque<Result<ExecOutput, HandError>>>,
    read_file: Mutex<VecDeque<Result<FileContent, HandError>>>,
    read_image: Mutex<VecDeque<Result<ImageContent, HandError>>>,
    write_file: Mutex<VecDeque<Result<WriteOutcome, HandError>>>,
    edit_file: Mutex<VecDeque<Result<EditOutcome, HandError>>>,
    list_dir: Mutex<VecDeque<Result<DirListing, HandError>>>,
}

impl Default for FakeHand {
    fn default() -> Self {
        Self {
            kind: HandKind::Fake,
            calls: Mutex::new(Vec::new()),
            exec: Mutex::new(VecDeque::new()),
            read_file: Mutex::new(VecDeque::new()),
            read_image: Mutex::new(VecDeque::new()),
            write_file: Mutex::new(VecDeque::new()),
            edit_file: Mutex::new(VecDeque::new()),
            list_dir: Mutex::new(VecDeque::new()),
        }
    }
}

impl FakeHand {
    /// A fake hand that reports [`HandKind::Fake`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Overrides the kind this fake reports, so a caller can exercise code that branches on it.
    #[must_use]
    pub fn with_kind(mut self, kind: HandKind) -> Self {
        self.kind = kind;
        self
    }

    /// Queues the next reply for [`Hand::exec`].
    pub fn script_exec(&self, reply: Result<ExecOutput, HandError>) {
        self.exec.lock().unwrap_or_else(poisoned).push_back(reply);
    }

    /// Queues the next reply for [`Hand::read_file`].
    pub fn script_read_file(&self, reply: Result<FileContent, HandError>) {
        self.read_file
            .lock()
            .unwrap_or_else(poisoned)
            .push_back(reply);
    }

    /// Queues the next reply for [`Hand::read_image`].
    pub fn script_read_image(&self, reply: Result<ImageContent, HandError>) {
        self.read_image
            .lock()
            .unwrap_or_else(poisoned)
            .push_back(reply);
    }

    /// Queues the next reply for [`Hand::write_file`].
    pub fn script_write_file(&self, reply: Result<WriteOutcome, HandError>) {
        self.write_file
            .lock()
            .unwrap_or_else(poisoned)
            .push_back(reply);
    }

    /// Queues the next reply for [`Hand::edit_file`].
    pub fn script_edit_file(&self, reply: Result<EditOutcome, HandError>) {
        self.edit_file
            .lock()
            .unwrap_or_else(poisoned)
            .push_back(reply);
    }

    /// Queues the next reply for [`Hand::list_dir`].
    pub fn script_list_dir(&self, reply: Result<DirListing, HandError>) {
        self.list_dir
            .lock()
            .unwrap_or_else(poisoned)
            .push_back(reply);
    }

    /// Every call this fake has been asked to perform, in order.
    pub fn calls(&self) -> Vec<FakeCall> {
        self.calls.lock().unwrap_or_else(poisoned).clone()
    }

    /// How many calls this fake has been asked to perform.
    pub fn call_count(&self) -> usize {
        self.calls.lock().unwrap_or_else(poisoned).len()
    }

    /// Forgets every recorded call, leaving queued replies alone.
    pub fn clear_calls(&self) {
        self.calls.lock().unwrap_or_else(poisoned).clear();
    }

    /// How many replies are still queued for each operation.
    pub fn pending_replies(&self) -> PendingReplies {
        PendingReplies {
            exec: self.exec.lock().unwrap_or_else(poisoned).len(),
            read_file: self.read_file.lock().unwrap_or_else(poisoned).len(),
            read_image: self.read_image.lock().unwrap_or_else(poisoned).len(),
            write_file: self.write_file.lock().unwrap_or_else(poisoned).len(),
            edit_file: self.edit_file.lock().unwrap_or_else(poisoned).len(),
            list_dir: self.list_dir.lock().unwrap_or_else(poisoned).len(),
        }
    }

    fn record(&self, call: FakeCall) {
        self.calls.lock().unwrap_or_else(poisoned).push(call);
    }
}

/// How many scripted replies a [`FakeHand`] still holds, per operation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PendingReplies {
    /// Queued [`Hand::exec`] replies.
    pub exec: usize,
    /// Queued [`Hand::read_file`] replies.
    pub read_file: usize,
    /// Queued [`Hand::read_image`] replies.
    pub read_image: usize,
    /// Queued [`Hand::write_file`] replies.
    pub write_file: usize,
    /// Queued [`Hand::edit_file`] replies.
    pub edit_file: usize,
    /// Queued [`Hand::list_dir`] replies.
    pub list_dir: usize,
}

/// Recovers a lock after a panic, so a failing test assertion cannot cascade into confusing
/// poisoning errors.
fn poisoned<T>(error: PoisonError<MutexGuard<'_, T>>) -> MutexGuard<'_, T> {
    error.into_inner()
}

#[async_trait]
impl Hand for FakeHand {
    fn kind(&self) -> HandKind {
        self.kind
    }

    async fn exec(
        &self,
        request: ExecRequest,
        _cancel: CancellationToken,
    ) -> Result<ExecOutput, HandError> {
        let operation = "exec";
        self.record(FakeCall::Exec(request));
        self.exec
            .lock()
            .unwrap_or_else(poisoned)
            .pop_front()
            .unwrap_or(Err(HandError::NotScripted { operation }))
    }

    async fn read_file(&self, request: ReadFileRequest) -> Result<FileContent, HandError> {
        let operation = "read_file";
        self.record(FakeCall::ReadFile(request));
        self.read_file
            .lock()
            .unwrap_or_else(poisoned)
            .pop_front()
            .unwrap_or(Err(HandError::NotScripted { operation }))
    }

    async fn read_image(&self, request: ReadImageRequest) -> Result<ImageContent, HandError> {
        let operation = "read_image";
        self.record(FakeCall::ReadImage(request));
        self.read_image
            .lock()
            .unwrap_or_else(poisoned)
            .pop_front()
            .unwrap_or(Err(HandError::NotScripted { operation }))
    }

    async fn write_file(&self, request: WriteFileRequest) -> Result<WriteOutcome, HandError> {
        let operation = "write_file";
        self.record(FakeCall::WriteFile(request));
        self.write_file
            .lock()
            .unwrap_or_else(poisoned)
            .pop_front()
            .unwrap_or(Err(HandError::NotScripted { operation }))
    }

    async fn edit_file(&self, request: EditFileRequest) -> Result<EditOutcome, HandError> {
        let operation = "edit_file";
        self.record(FakeCall::EditFile(request));
        self.edit_file
            .lock()
            .unwrap_or_else(poisoned)
            .pop_front()
            .unwrap_or(Err(HandError::NotScripted { operation }))
    }

    async fn list_dir(&self, request: ListDirRequest) -> Result<DirListing, HandError> {
        let operation = "list_dir";
        self.record(FakeCall::ListDir(request));
        self.list_dir
            .lock()
            .unwrap_or_else(poisoned)
            .pop_front()
            .unwrap_or(Err(HandError::NotScripted { operation }))
    }
}
