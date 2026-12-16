//! Argument checks shared by the built-in tools.
//!
//! A check reports an [`ArgumentError`] saying what was wrong; the tool that ran the check turns
//! it into a [`ToolError::InvalidArguments`] naming itself, so every rejection reaches the model
//! with the tool's name in it. Keeping the checks here makes the wording consistent across tools.

use agent_plugin::ToolError;
use thiserror::Error;

/// Why a tool rejected one of its arguments.
///
/// This is an internal description of the problem, not the error the model sees: a tool maps it
/// through [`ArgumentError::for_tool`] to add its own name.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub(crate) enum ArgumentError {
    /// A string argument was empty.
    ///
    /// Whitespace is not treated as empty: it can be meaningful, for example in the `old` text of
    /// an edit.
    #[error("`{field}` must not be empty")]
    Empty {
        /// The argument's name.
        field: &'static str,
    },
    /// A numeric argument was below its minimum.
    #[error("`{field}` must be at least {minimum}, but was {value}")]
    BelowMinimum {
        /// The argument's name.
        field: &'static str,
        /// The smallest accepted value.
        minimum: u64,
        /// The value the caller supplied.
        value: u64,
    },
    /// A string argument contained characters it may not contain.
    #[error("`{field}` must not contain {forbidden}, but was `{value}`")]
    Forbidden {
        /// The argument's name.
        field: &'static str,
        /// A description of what is not allowed.
        forbidden: &'static str,
        /// The value the caller supplied.
        value: String,
    },
    /// The arguments are malformed in a way no other variant describes.
    #[error("{message}")]
    Invalid {
        /// What was wrong.
        message: String,
    },
}

impl ArgumentError {
    /// Describes an empty string argument.
    pub(crate) fn empty(field: &'static str) -> Self {
        Self::Empty { field }
    }

    /// Describes a numeric argument below its minimum.
    pub(crate) fn below_minimum(field: &'static str, minimum: u64, value: u64) -> Self {
        Self::BelowMinimum {
            field,
            minimum,
            value,
        }
    }

    /// Describes a string argument containing forbidden characters.
    pub(crate) fn forbidden(field: &'static str, forbidden: &'static str, value: &str) -> Self {
        Self::Forbidden {
            field,
            forbidden,
            value: value.to_owned(),
        }
    }

    /// Describes a malformed argument no other variant covers.
    pub(crate) fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid {
            message: message.into(),
        }
    }

    /// Turns this description into the invalid-arguments error for a named tool.
    pub(crate) fn for_tool(self, tool: &str) -> ToolError {
        ToolError::invalid_arguments(tool, self.to_string())
    }
}

/// Rejects an empty string argument.
///
/// # Errors
///
/// Returns [`ArgumentError::Empty`] when `value` has no characters. A value made only of
/// whitespace is accepted, because whitespace can be meaningful for some arguments.
pub(crate) fn require_non_empty(field: &'static str, value: &str) -> Result<(), ArgumentError> {
    if value.is_empty() {
        return Err(ArgumentError::empty(field));
    }
    Ok(())
}

/// Rejects a numeric argument below `minimum`.
///
/// # Errors
///
/// Returns [`ArgumentError::BelowMinimum`] when `value < minimum`.
pub(crate) fn require_at_least(
    field: &'static str,
    value: u64,
    minimum: u64,
) -> Result<(), ArgumentError> {
    if value < minimum {
        return Err(ArgumentError::below_minimum(field, minimum, value));
    }
    Ok(())
}
