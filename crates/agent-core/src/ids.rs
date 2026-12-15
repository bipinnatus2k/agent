//! Stable identifiers used by persisted Conversation data.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// An error returned when an identifier is empty.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum IdError {
    /// An identifier or generator prefix is empty.
    #[error("an identifier cannot be empty")]
    Empty,
    /// The deterministic counter reached its representable limit.
    #[error("the deterministic id counter is exhausted")]
    Exhausted,
    /// A Child Conversation is its own Parent.
    #[error("a Conversation cannot be its own Parent")]
    SelfParent,
}

macro_rules! string_id {
    ($name:ident) => {
        #[doc = concat!("A stable ", stringify!($name), " identifier.")]
        #[non_exhaustive]
        #[derive(
            Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
        )]
        #[serde(try_from = "String")]
        pub struct $name(String);

        impl TryFrom<String> for $name {
            type Error = IdError;

            fn try_from(value: String) -> Result<Self, Self::Error> {
                Self::new(value)
            }
        }

        impl $name {
            /// Creates an identifier, rejecting an empty value.
            pub fn new(value: impl Into<String>) -> Result<Self, IdError> {
                let value = value.into();
                if value.is_empty() {
                    return Err(IdError::Empty);
                }
                Ok(Self(value))
            }

            /// Returns the stable string representation.
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str(&self.0)
            }
        }
    };
}

string_id!(ConversationId);
string_id!(EntryId);
string_id!(RunId);
string_id!(ToolCallId);
string_id!(AttentionId);
string_id!(OutputRef);

/// Generates reproducible ids for tests and deterministic in-process uses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdGenerator {
    prefix: String,
    next: u64,
}

impl IdGenerator {
    /// Starts a counter-based generator with a caller-chosen prefix.
    pub fn new(prefix: impl Into<String>) -> Result<Self, IdError> {
        let prefix = prefix.into();
        if prefix.is_empty() {
            return Err(IdError::Empty);
        }
        Ok(Self { prefix, next: 0 })
    }

    /// Generates the next Entry id.
    pub fn next_entry_id(&mut self) -> Result<EntryId, IdError> {
        let value = self.take()?;
        Ok(EntryId(format!("{}-entry-{value}", self.prefix)))
    }

    /// Generates the next Run id.
    pub fn next_run_id(&mut self) -> Result<RunId, IdError> {
        let value = self.take()?;
        Ok(RunId(format!("{}-run-{value}", self.prefix)))
    }

    /// Generates the next Conversation id.
    pub fn next_conversation_id(&mut self) -> Result<ConversationId, IdError> {
        let value = self.take()?;
        Ok(ConversationId(format!(
            "{}-conversation-{value}",
            self.prefix
        )))
    }

    fn take(&mut self) -> Result<u64, IdError> {
        let value = self.next;
        self.next = self.next.checked_add(1).ok_or(IdError::Exhausted)?;
        Ok(value)
    }
}
