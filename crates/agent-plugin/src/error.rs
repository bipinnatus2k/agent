//! The error a Tool returns when it cannot produce a tool result.

use thiserror::Error;

/// An error raised while a Tool executes.
///
/// An ordinary tool failure is not an error: a Hand tool reports it as
/// [`ToolCallResponse::failed`](crate::ToolCallResponse) so the model can see what went wrong
/// and the Run continues. `ToolError` is for a call that could not be turned into a result at
/// all, such as arguments that do not parse or a Hand that could not be reached.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ToolError {
    /// The arguments did not parse as JSON or did not match the tool's schema.
    #[error("tool `{tool}` received invalid arguments: {message}")]
    InvalidArguments {
        /// The name of the tool that rejected the arguments.
        tool: String,
        /// What was wrong with the arguments.
        message: String,
    },
    /// The tool itself failed before it could produce a result.
    #[error("tool `{tool}` failed: {message}")]
    Failed {
        /// The name of the tool that failed.
        tool: String,
        /// What went wrong.
        message: String,
    },
    /// The Conversation's Hand could not run the delegated work.
    #[error("the Hand could not run the work: {0}")]
    Hand(String),
    /// The image a Hand returned could not be used.
    ///
    /// This covers image bytes whose mime type is malformed and bytes the archive could not
    /// store. The Transcript keeps only references, so an image that cannot be stored cannot be
    /// shown to the model.
    #[error("the tool's image could not be used: {0}")]
    Image(String),
}

impl ToolError {
    /// Creates a [`ToolError::InvalidArguments`] error for a named tool.
    pub fn invalid_arguments(tool: impl Into<String>, message: impl Into<String>) -> Self {
        Self::InvalidArguments {
            tool: tool.into(),
            message: message.into(),
        }
    }

    /// Creates a [`ToolError::Failed`] error for a named tool.
    pub fn failed(tool: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Failed {
            tool: tool.into(),
            message: message.into(),
        }
    }

    /// Creates a [`ToolError::Hand`] error.
    pub fn hand(message: impl Into<String>) -> Self {
        Self::Hand(message.into())
    }

    /// Creates a [`ToolError::Image`] error.
    pub fn image(message: impl Into<String>) -> Self {
        Self::Image(message.into())
    }
}
