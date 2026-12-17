//! Wire request and response types shared by the Restate handlers, the CLI and the tests.
//!
//! Every type is plain serde data so the CLI can send it as JSON through Restate ingress and
//! decode replies without depending on the runtime internals.

use agent_core::{
    AnswerValue, AttentionId, AttentionKind, ConversationId, Entry, ImageRef, ToolCallId,
};
use serde::{Deserialize, Serialize};

/// An Input delivered to a Conversation through its `submit` handler.
///
/// The tag shape matches the brief's wire format: `{"kind":"message","content":{...}}` and so on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "content", rename_all = "snake_case")]
pub enum SubmitInput {
    /// A message from a user or another Conversation.
    Message {
        /// The message text.
        text: String,
        /// When `true` and a Run is active, the message takes effect at the next Step (a Steer);
        /// when `false` it starts the next Run after the current one ends (a Follow-up).
        #[serde(default)]
        steer: bool,
    },
    /// The result of a dispatched Hand tool call.
    ToolResult {
        /// The call this result answers.
        call_id: ToolCallId,
        /// The tool that produced the result.
        tool_name: String,
        /// The output text shown to the model.
        output: String,
        /// Whether the tool call failed.
        #[serde(default)]
        failed: bool,
        /// Images the tool returned; their bytes are already stored in the archive.
        #[serde(default)]
        images: Vec<ImageRef>,
    },
    /// A report from a Child Conversation.
    ChildReport {
        /// The reporting Child.
        child_id: ConversationId,
        /// The report text.
        report: String,
    },
    /// A human Answer to an open Attention.
    Answer {
        /// The Attention being answered.
        attention_id: AttentionId,
        /// What the human answered.
        value: AnswerValue,
    },
    /// A timer that the runtime scheduled (for example a `wait` timeout).
    Timer {
        /// The timer name stored with the pending wait.
        name: String,
    },
}

/// Acknowledgement returned by `submit`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubmitAck {
    /// Whether the input was accepted and recorded. `false` means the input was ignored (for
    /// example a stale Answer or a ToolResult for a call that is not open).
    pub accepted: bool,
    /// Whether this input started a new Run.
    pub started: bool,
    /// The active Run after the input was handled, when there is one.
    pub run_id: Option<String>,
}

impl SubmitAck {
    /// A rejected acknowledgement with no Run.
    pub fn rejected() -> Self {
        Self {
            accepted: false,
            started: false,
            run_id: None,
        }
    }
}

/// Acknowledgement returned by `stop`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StopAck {
    /// Whether an active Run was stopped.
    pub stopped: bool,
    /// The Run that was stopped, when there was one.
    pub run_id: Option<String>,
}

/// Request for the Conversation's `init` handler, used by a Parent before starting a Child.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InitRequest {
    /// Working root override for the new Conversation, or `None` for the runtime default.
    #[serde(default)]
    pub root: Option<String>,
}

/// Structured details about a pending Attention returned by `status`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingAttentionInfo {
    /// Identifier of the open Attention.
    pub id: AttentionId,
    /// The question or approval prompt.
    pub question: String,
}

/// Reply returned by the Conversation's shared `status` handler.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatusReply {
    /// Human-readable description of the Conversation's state.
    pub text: String,
    /// Identifier of the active Run, if any.
    pub run_id: Option<String>,
    /// Number of Steps the active Run has taken so far; zero when idle.
    pub step: u32,
    /// One of `idle`, `running`, `waiting_human` or `waiting_children`.
    pub status: String,
    /// The pending Attention, if the Conversation is waiting for a human.
    pub pending_attention: Option<PendingAttentionInfo>,
}

impl Default for StatusReply {
    fn default() -> Self {
        Self {
            text: "idle".to_owned(),
            run_id: None,
            step: 0,
            status: "idle".to_owned(),
            pending_attention: None,
        }
    }
}

fn default_page_limit() -> u32 {
    100
}

/// Request for the Conversation's shared `entries` handler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageRequest {
    /// First sequence number to return, inclusive.
    #[serde(default)]
    pub from_sequence: u64,
    /// Maximum number of Entries to return. Zero returns no Entries.
    #[serde(default = "default_page_limit")]
    pub limit: u32,
}

impl Default for PageRequest {
    fn default() -> Self {
        Self {
            from_sequence: 0,
            limit: default_page_limit(),
        }
    }
}

/// Reply of the Conversation's shared `entries` handler.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageReply {
    /// Entries in ascending sequence order, starting at `from_sequence` and bounded by `limit`.
    pub entries: Vec<Entry>,
    /// Sequence of the last returned Entry, or `None` when the page is empty.
    pub last_sequence: Option<u64>,
}

/// One open Attention in the `Asks` object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AskRecord {
    /// Key of the Conversation that raised the Attention.
    pub conversation: String,
    /// Identifier of the Attention within that Conversation.
    pub attention_id: AttentionId,
    /// The question or approval prompt shown to the human.
    pub prompt: String,
    /// Whether a text answer or an approval is wanted.
    pub kind: AttentionKind,
}

/// Request to remove one Attention from the `Asks` object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AskResolution {
    /// Key of the Conversation that raised the Attention.
    pub conversation: String,
    /// Identifier of the Attention to remove.
    pub attention_id: AttentionId,
}

/// Request for the `HandWorker` service: execute one Hand tool call and report the result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolRunRequest {
    /// Key of the Conversation that dispatched the call.
    pub conversation: String,
    /// The call being executed.
    pub call_id: ToolCallId,
    /// Name of the Hand tool.
    pub tool_name: String,
    /// Raw arguments JSON as the model produced it (possibly rewritten by a hook).
    pub arguments: String,
    /// Working root to use, or `None` for the runtime default.
    #[serde(default)]
    pub root: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::ConversationId;

    #[test]
    fn submit_input_uses_the_kind_content_tag() {
        let input = SubmitInput::Message {
            text: "hi".to_owned(),
            steer: true,
        };
        let value = serde_json::to_value(&input).expect("serialize");
        assert_eq!(value["kind"], "message");
        assert_eq!(value["content"]["text"], "hi");
        assert_eq!(value["content"]["steer"], true);
        let round_trip: SubmitInput = serde_json::from_value(value).expect("deserialize");
        assert_eq!(round_trip, input);
    }

    #[test]
    fn answer_input_round_trips_nested_answer_value() {
        let input = SubmitInput::Answer {
            attention_id: AttentionId::new("attn-1").expect("id"),
            value: AnswerValue::Approved,
        };
        let value = serde_json::to_value(&input).expect("serialize");
        assert_eq!(value["kind"], "answer");
        assert_eq!(value["content"]["value"]["kind"], "approved");
        let round_trip: SubmitInput = serde_json::from_value(value).expect("deserialize");
        assert_eq!(round_trip, input);
    }

    #[test]
    fn child_report_and_tool_result_round_trip() {
        let report = SubmitInput::ChildReport {
            child_id: ConversationId::new("me/scout").expect("id"),
            report: "done".to_owned(),
        };
        let round_trip: SubmitInput =
            serde_json::from_value(serde_json::to_value(&report).expect("serialize"))
                .expect("deserialize");
        assert_eq!(round_trip, report);

        let tool_result = SubmitInput::ToolResult {
            call_id: ToolCallId::new("call-1").expect("id"),
            tool_name: "shell".to_owned(),
            output: "output".to_owned(),
            failed: true,
            images: Vec::new(),
        };
        let round_trip: SubmitInput =
            serde_json::from_value(serde_json::to_value(&tool_result).expect("serialize"))
                .expect("deserialize");
        assert_eq!(round_trip, tool_result);
    }

    #[test]
    fn page_request_defaults_to_a_hundred_entries_from_zero() {
        let request: PageRequest = serde_json::from_str("{}").expect("deserialize");
        assert_eq!(request, PageRequest::default());
        assert_eq!(request.limit, 100);
    }
}
