//! Hooks: what a Plugin may observe or adjust in a Step without contributing a Tool.
//!
//! A hook is represented as a [`Hook`] enum whose variants hold boxed closures. A plugin returns
//! only the variants it needs; `Vec<Hook>` may be empty, or may contain any subset. The runtime
//! matches on the variant and calls the handlers in the order the resolved plugins supply them.
//!
//! The handlers are deliberately synchronous. A hook observes or adjusts a decision the Step is
//! already making and must return quickly; work that needs I/O, a model or a human belongs in a
//! Tool (or, for approvals, in a [`HookVerdict::Ask`] that the runtime turns into an Attention).
//! Keeping hooks synchronous also keeps [`Hook`] object-safe and easy to store in a plugin.

use std::fmt;
use std::sync::Arc;

use agent_core::{ContextEntry, ImageRef, RunId, RunStatus, ToolCallId};

use crate::ToolCallRequest;

/// A handler called before a tool call runs.
pub type BeforeToolHandler = Arc<dyn Fn(&ToolCallRequest) -> HookVerdict + Send + Sync + 'static>;

/// A handler called after a tool call finishes; `Some` replaces the output text.
///
/// The [`ToolResultView`] the handler receives also lists the images the result carried, but this
/// version has no way to change or drop them: the handler's return value is only the replacement
/// output text.
pub type AfterToolHandler = Arc<dyn Fn(&ToolResultView) -> Option<String> + Send + Sync + 'static>;

/// A handler notified of the model-visible entries before a model request.
pub type BeforeRequestHandler = Arc<dyn Fn(&[ContextEntry]) + Send + Sync + 'static>;

/// A handler notified when a Run ends.
pub type RunEndHandler = Arc<dyn Fn(&RunEnd) + Send + Sync + 'static>;

/// A finished tool result as seen by an [`Hook::AfterTool`] hook.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolResultView {
    /// The identifier of the call that produced the result.
    pub call_id: ToolCallId,
    /// The name of the Tool that ran.
    pub tool_name: String,
    /// The output text before any hook changes it.
    pub output: String,
    /// Whether the tool call failed.
    pub failed: bool,
    /// References to the images the result carried, in the order the tool produced them.
    ///
    /// The view exists so a hook can know that a result carries images, for example to redact a
    /// secret next to them or to record them. A hook is informed of the images but cannot change
    /// them yet: its return value is only the replacement output text.
    pub images: Vec<ImageRef>,
}

impl ToolResultView {
    /// Creates the view of a finished tool result that carries no images.
    pub fn new(
        call_id: ToolCallId,
        tool_name: impl Into<String>,
        output: impl Into<String>,
        failed: bool,
    ) -> Self {
        Self {
            call_id,
            tool_name: tool_name.into(),
            output: output.into(),
            failed,
            images: Vec::new(),
        }
    }

    /// Returns this view with the given image references, replacing any already attached.
    pub fn with_images(mut self, images: Vec<ImageRef>) -> Self {
        self.images = images;
        self
    }
}

/// What a [`Hook::BeforeTool`] hook says about a tool call it saw.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HookVerdict {
    /// The hook has no opinion; the configured rules decide.
    Continue,
    /// Refuse the call. The string is the reason shown to the model.
    Deny(String),
    /// A human must approve the call first. The string is the question asked.
    Ask(String),
    /// Replace the arguments JSON. The runtime re-validates the rewritten arguments against the
    /// tool's schema and re-applies the configured permission rules before running the call, so
    /// a rewrite cannot bypass a Verdict.
    Rewrite(String),
}

/// A hook a Plugin contributes.
///
/// Only the variants a plugin returns are present, so a plugin supplies a subset by construction.
/// The same handler type may appear more than once; the runtime runs them in plugin order.
#[derive(Clone)]
pub enum Hook {
    /// Sees each tool call before it runs and may continue, deny, ask a human or rewrite the
    /// arguments.
    BeforeTool(BeforeToolHandler),
    /// Sees each finished tool result and may replace its output text, for example to redact a
    /// secret. The result's images are visible on the view but cannot be changed in this version.
    AfterTool(AfterToolHandler),
    /// Is notified of the model-visible entries before a model request. Notification only: the
    /// model context is rebuilt from the append-only Transcript on every request, and nothing
    /// edits history between requests, so a hook cannot change what the model sees.
    BeforeRequest(BeforeRequestHandler),
    /// Is notified when a Run ends, with its status and reason.
    RunEnd(RunEndHandler),
}

impl Hook {
    /// Creates a `before_tool` hook.
    pub fn before_tool<F>(handler: F) -> Self
    where
        F: Fn(&ToolCallRequest) -> HookVerdict + Send + Sync + 'static,
    {
        Self::BeforeTool(Arc::new(handler))
    }

    /// Creates an `after_tool` hook.
    pub fn after_tool<F>(handler: F) -> Self
    where
        F: Fn(&ToolResultView) -> Option<String> + Send + Sync + 'static,
    {
        Self::AfterTool(Arc::new(handler))
    }

    /// Creates a `before_request` hook.
    pub fn before_request<F>(handler: F) -> Self
    where
        F: Fn(&[ContextEntry]) + Send + Sync + 'static,
    {
        Self::BeforeRequest(Arc::new(handler))
    }

    /// Creates a `run_end` hook.
    pub fn run_end<F>(handler: F) -> Self
    where
        F: Fn(&RunEnd) + Send + Sync + 'static,
    {
        Self::RunEnd(Arc::new(handler))
    }

    /// Returns which kind of hook this is, without calling it.
    pub fn kind(&self) -> HookKind {
        match self {
            Self::BeforeTool(_) => HookKind::BeforeTool,
            Self::AfterTool(_) => HookKind::AfterTool,
            Self::BeforeRequest(_) => HookKind::BeforeRequest,
            Self::RunEnd(_) => HookKind::RunEnd,
        }
    }
}

impl fmt::Debug for Hook {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_tuple("Hook").field(&self.kind()).finish()
    }
}

/// The kind of a [`Hook`], useful for grouping without invoking a handler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HookKind {
    /// A `before_tool` hook.
    BeforeTool,
    /// An `after_tool` hook.
    AfterTool,
    /// A `before_request` hook.
    BeforeRequest,
    /// A `run_end` hook.
    RunEnd,
}

/// A notification that a Run ended.
///
/// `status` is the terminal status the runtime recorded; `reason` is the human-readable reason it
/// hands to plugins, for example a stop request or the error that ended the Run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunEnd {
    /// The Run that ended.
    pub run_id: RunId,
    /// The terminal status of the Run.
    pub status: RunStatus,
    /// Why the Run ended, for logging and plugin decisions.
    pub reason: String,
}

impl RunEnd {
    /// Creates the notification for a finished Run.
    pub fn new(run_id: RunId, status: RunStatus, reason: impl Into<String>) -> Self {
        Self {
            run_id,
            status,
            reason: reason.into(),
        }
    }
}
