//! The durable Conversation unit and its Parent relationship.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::ids::{ConversationId, IdError};
use crate::transcript::Transcript;

/// The durable unit of work; Agents and Child conversations share this shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Conversation {
    id: ConversationId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    parent_id: Option<ConversationId>,
    #[serde(default)]
    transcript: Transcript,
}

impl Conversation {
    /// Creates a root Conversation with an empty Transcript.
    pub fn new(id: ConversationId) -> Self {
        Self {
            id,
            parent_id: None,
            transcript: Transcript::new(),
        }
    }

    /// Creates a Child Conversation linked to its Parent.
    pub fn child(id: ConversationId, parent_id: ConversationId) -> Result<Self, IdError> {
        if id == parent_id {
            return Err(IdError::SelfParent);
        }
        Ok(Self {
            id,
            parent_id: Some(parent_id),
            transcript: Transcript::new(),
        })
    }

    /// Creates a Conversation from externally persisted parts.
    pub fn from_parts(
        id: ConversationId,
        parent_id: Option<ConversationId>,
        transcript: Transcript,
    ) -> Result<Self, IdError> {
        if parent_id.as_ref().is_some_and(|parent| parent == &id) {
            return Err(IdError::SelfParent);
        }
        Ok(Self {
            id,
            parent_id,
            transcript,
        })
    }

    /// Returns this Conversation's stable identifier.
    pub fn id(&self) -> &ConversationId {
        &self.id
    }

    /// Returns the Parent Conversation, or `None` for a root Conversation.
    pub fn parent_id(&self) -> Option<&ConversationId> {
        self.parent_id.as_ref()
    }

    /// Returns the append-only Transcript.
    pub fn transcript(&self) -> &Transcript {
        &self.transcript
    }

    /// Returns the Transcript for appending validated Entries.
    pub fn transcript_mut(&mut self) -> &mut Transcript {
        &mut self.transcript
    }
}
