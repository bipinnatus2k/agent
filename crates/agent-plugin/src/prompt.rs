//! Prompt sections a Plugin contributes and the slot the runtime places them in.

use serde::{Deserialize, Serialize};

/// Where the runtime places a [`PromptSection`] in a model request.
///
/// The slots name the purpose of the text, not its position in the final request; assembling the
/// request belongs to the runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptSlot {
    /// Who the agent is: its identity, role and point of view.
    Preamble,
    /// Standing instructions the agent should keep following for the whole Conversation, for
    /// example the contents of an `agent.md` file.
    Instructions,
    /// Facts the model cannot know by itself: the working directory, the shell, the operating
    /// system, the current date.
    Environment,
}

/// One piece of prompt text contributed by a Plugin.
///
/// This is plain data. A Plugin contributes sections through
/// [`Plugin::prompt_sections`](crate::Plugin::prompt_sections); the runtime decides how to order
/// and render them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptSection {
    /// Where the runtime places this text.
    pub slot: PromptSlot,
    /// The text itself.
    pub text: String,
}

impl PromptSection {
    /// Creates a section for a slot.
    pub fn new(slot: PromptSlot, text: impl Into<String>) -> Self {
        Self {
            slot,
            text: text.into(),
        }
    }
}
