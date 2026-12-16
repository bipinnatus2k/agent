//! Assembly of a streamed reply from `genai` stream events.
//!
//! The public `genai` stream reports tool calls as growing chunks (each chunk carries the
//! arguments accumulated so far, and some providers emit a whole call in one chunk), text and
//! reasoning as deltas, and a terminal event with optionally captured usage, stop reason, and
//! final content. [`StreamAccumulator`] turns that into one [`ModelReply`] and forwards deltas
//! to a [`ProgressSink`]. It performs no I/O, so it is fully testable without a network.

use agent_core::ToolCall;

use crate::genai::convert::{arguments_string, core_tool_call, stop_reason, usage_from_genai};
use crate::progress::ProgressSink;
use crate::reply::{ModelReply, Usage};
use genai::chat::{
    ChatStreamEvent,
    ChatStreamEvent::{
        Chunk, End, Heartbeat, ReasoningChunk, Start, ThoughtSignatureChunk, ToolCallChunk,
    },
    StreamEnd,
};

/// One tool call still being assembled from stream chunks.
#[derive(Debug, Clone)]
struct PendingToolCall {
    call_id: String,
    name: String,
    arguments: String,
}

/// Content captured by the provider's terminal event, which wins over the assembled chunks.
#[derive(Debug)]
struct CapturedContent {
    text: Option<String>,
    reasoning: Option<String>,
    tool_calls: Option<Vec<ToolCall>>,
    usage: Usage,
    stop: Option<genai::chat::StopReason>,
}

/// Accumulates one streamed reply.
///
/// Push every event in order, then call [`StreamAccumulator::finish`].
#[derive(Debug, Default)]
pub struct StreamAccumulator {
    text: String,
    reasoning: String,
    tool_calls: Vec<PendingToolCall>,
    captured: Option<CapturedContent>,
}

impl StreamAccumulator {
    /// Creates an empty accumulator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Consumes one stream event, forwarding its deltas to `progress`.
    ///
    /// Progress delivery is best-effort: a full or dropped receiver loses deltas but never
    /// affects the assembled reply.
    pub fn push(&mut self, event: ChatStreamEvent, progress: &ProgressSink) {
        match event {
            Start | Heartbeat | ThoughtSignatureChunk(_) => {}
            Chunk(chunk) => {
                self.text.push_str(&chunk.content);
                progress.text_delta(chunk.content);
            }
            ReasoningChunk(chunk) => {
                self.reasoning.push_str(&chunk.content);
                progress.reasoning_delta(chunk.content);
            }
            ToolCallChunk(chunk) => self.merge_tool_call(chunk.tool_call),
            End(end) => self.capture(end),
        }
    }

    /// Builds the complete reply.
    ///
    /// Content captured by the provider's terminal event is authoritative; the accumulated
    /// chunks are the fallback for providers or streams that end without captured content.
    pub fn finish(self) -> ModelReply {
        let Self {
            text,
            reasoning,
            tool_calls,
            captured,
        } = self;
        let assembled = || {
            tool_calls
                .iter()
                .enumerate()
                .filter_map(|(index, pending)| assembled_tool_call(pending, index))
                .collect::<Vec<_>>()
        };
        let reasoning = if reasoning.is_empty() {
            None
        } else {
            Some(reasoning)
        };
        let Some(captured) = captured else {
            let tool_calls = assembled();
            let stop = stop_reason(None, !tool_calls.is_empty());
            return ModelReply::new(text, reasoning, tool_calls, Usage::zero(), stop);
        };
        let tool_calls = captured.tool_calls.unwrap_or_else(assembled);
        let stop = stop_reason(captured.stop.as_ref(), !tool_calls.is_empty());
        ModelReply::new(
            captured.text.unwrap_or(text),
            captured.reasoning.or(reasoning),
            tool_calls,
            captured.usage,
            stop,
        )
    }

    /// Merges a tool-call chunk into the call it belongs to.
    fn merge_tool_call(&mut self, call: genai::chat::ToolCall) {
        let arguments = arguments_string(&call.fn_arguments);
        let existing = if call.call_id.is_empty() {
            self.tool_calls
                .iter_mut()
                .rev()
                .find(|pending| pending.call_id.is_empty())
        } else {
            self.tool_calls
                .iter_mut()
                .find(|pending| pending.call_id == call.call_id)
        };
        match existing {
            Some(pending) => {
                if !call.fn_name.is_empty() {
                    pending.name = call.fn_name;
                }
                if !arguments.is_empty() {
                    // The public stream emits the arguments accumulated so far, so the latest
                    // non-empty value is the most complete one.
                    pending.arguments = arguments;
                }
            }
            None => {
                self.tool_calls.push(PendingToolCall {
                    call_id: call.call_id,
                    name: call.fn_name,
                    arguments,
                });
            }
        }
    }

    /// Records the terminal event's captured content, usage, and stop reason.
    fn capture(&mut self, end: StreamEnd) {
        let StreamEnd {
            captured_usage,
            captured_stop_reason,
            captured_content,
            captured_reasoning_content,
            captured_response_id: _,
        } = end;
        let text = captured_content
            .as_ref()
            .and_then(|content| content.joined_texts());
        let tool_calls = captured_content.as_ref().map(|content| {
            content
                .tool_calls()
                .into_iter()
                .enumerate()
                .filter_map(|(index, call)| core_tool_call(call, index))
                .collect::<Vec<_>>()
        });
        let reasoning = captured_reasoning_content
            .filter(|reasoning| !reasoning.is_empty())
            .or_else(|| captured_content.and_then(|content| content.joined_reasoning_content()));
        self.captured = Some(CapturedContent {
            text,
            reasoning,
            tool_calls,
            usage: captured_usage
                .as_ref()
                .map(usage_from_genai)
                .unwrap_or_default(),
            stop: captured_stop_reason,
        });
    }
}

/// Builds a complete `agent-core` tool call from an assembled chunk sequence.
fn assembled_tool_call(pending: &PendingToolCall, index: usize) -> Option<ToolCall> {
    let raw_id = if pending.call_id.is_empty() {
        format!("call-{index}")
    } else {
        pending.call_id.clone()
    };
    let call_id = agent_core::ToolCallId::new(raw_id).ok()?;
    Some(ToolCall::new(
        call_id,
        pending.name.clone(),
        pending.arguments.clone(),
    ))
}
