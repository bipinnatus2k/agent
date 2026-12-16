//! Best-effort progress reporting for streaming adapters.
//!
//! Deltas are a display side channel: the durable result of a Step is always the complete
//! [`crate::ModelReply`]. A sink whose receiver is full or dropped loses deltas and must never
//! fail or slow down the model call.

use tokio::sync::mpsc;

/// One streamed delta reported while a reply is being produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProgressEvent {
    /// A piece of visible assistant text.
    TextDelta(String),
    /// A piece of model reasoning that is not part of the visible answer.
    ReasoningDelta(String),
}

/// A cheap, cloneable handle an adapter uses to report streamed deltas.
///
/// Sending never blocks and never fails: if the receiver is full or gone the delta is
/// dropped, because only the complete reply is durable.
#[derive(Debug, Clone, Default)]
pub struct ProgressSink {
    sender: Option<mpsc::Sender<ProgressEvent>>,
}

impl ProgressSink {
    /// Creates a sink that reports through `sender`.
    pub fn new(sender: mpsc::Sender<ProgressEvent>) -> Self {
        Self {
            sender: Some(sender),
        }
    }

    /// Creates a sink that ignores every delta.
    pub fn noop() -> Self {
        Self { sender: None }
    }

    /// Creates a sink and the matching receiver, so a caller can forward deltas to a display.
    pub fn channel(capacity: usize) -> (Self, mpsc::Receiver<ProgressEvent>) {
        let (sender, receiver) = mpsc::channel(capacity);
        (Self::new(sender), receiver)
    }

    /// Returns whether deltas go anywhere at all.
    pub fn is_enabled(&self) -> bool {
        self.sender.is_some()
    }

    /// Reports a delta without blocking, dropping it when the receiver is full or gone.
    ///
    /// Returns `true` when the delta was queued. A `false` result is informational; callers
    /// must not treat it as an error.
    pub fn send(&self, event: ProgressEvent) -> bool {
        let Some(sender) = &self.sender else {
            return false;
        };
        sender.try_send(event).is_ok()
    }

    /// Reports a visible text delta without blocking.
    pub fn text_delta(&self, delta: impl Into<String>) -> bool {
        self.send(ProgressEvent::TextDelta(delta.into()))
    }

    /// Reports a reasoning delta without blocking.
    pub fn reasoning_delta(&self, delta: impl Into<String>) -> bool {
        self.send(ProgressEvent::ReasoningDelta(delta.into()))
    }
}
