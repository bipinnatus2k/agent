//! Shared helpers for the `agent-model` integration tests.
#![allow(dead_code)]

use agent_core::{
    AnswerValue, AttentionId, AttentionKind, Entry, EntryId, EntryKind, EntryMeta, IdGenerator,
    ImageRef, ModelContext, OutputRef, Run, RunId, RunStatus, ToolCall, ToolCallId, ToolOutput,
    ToolOutputPolicy, Transcript, build_model_context,
};

/// A small Transcript builder that appends entries in a single branch.
pub struct Fixture {
    transcript: Transcript,
    ids: IdGenerator,
    run: RunId,
    leaf: Option<EntryId>,
}

impl Fixture {
    /// Starts an empty transcript with one active Run.
    pub fn new() -> Self {
        let mut ids = IdGenerator::new("t").expect("test id prefix");
        let run = ids.next_run_id().expect("run id");
        let mut transcript = Transcript::new();
        transcript
            .add_run(Run::new(run.clone(), RunStatus::Active, None))
            .expect("run");
        Self {
            transcript,
            ids,
            run,
            leaf: None,
        }
    }

    /// Appends one entry under the current leaf and returns its id.
    pub fn append(&mut self, kind: EntryKind) -> EntryId {
        let id = self.ids.next_entry_id().expect("entry id");
        let sequence = self.transcript.entries().len() as u64;
        let meta = EntryMeta::new(id.clone(), self.leaf.clone(), self.run.clone(), sequence);
        self.transcript
            .append(Entry::new(meta, kind))
            .expect("append entry");
        self.leaf = Some(id.clone());
        id
    }

    /// Appends a user message.
    pub fn user(&mut self, text: &str) -> EntryId {
        self.append(EntryKind::UserMessage {
            text: text.to_owned(),
        })
    }

    /// Appends an assistant message.
    pub fn assistant(&mut self, text: &str, tool_calls: Vec<ToolCall>) -> EntryId {
        self.append(EntryKind::AssistantMessage {
            text: text.to_owned(),
            reasoning: None,
            tool_calls,
        })
    }

    /// Appends a tool result.
    pub fn tool_result(
        &mut self,
        call_id: &ToolCallId,
        tool_name: &str,
        output: ToolOutput,
        failed: bool,
    ) -> EntryId {
        self.append(EntryKind::ToolResult {
            call_id: call_id.clone(),
            tool_name: tool_name.to_owned(),
            output,
            failed,
        })
    }

    /// Appends a tool result that carries image references.
    pub fn tool_result_with_images(
        &mut self,
        call_id: &ToolCallId,
        tool_name: &str,
        output: ToolOutput,
        images: Vec<ImageRef>,
        failed: bool,
    ) -> EntryId {
        let id = self.ids.next_entry_id().expect("entry id");
        let sequence = self.transcript.entries().len() as u64;
        let meta = EntryMeta::new(id.clone(), self.leaf.clone(), self.run.clone(), sequence);
        self.transcript
            .append(Entry::tool_result_with_images(
                meta,
                call_id.clone(),
                tool_name,
                output,
                images,
                failed,
            ))
            .expect("append entry");
        self.leaf = Some(id.clone());
        id
    }

    /// Builds the model context of the current branch.
    pub fn context(&self) -> ModelContext {
        build_model_context(&self.transcript, self.leaf.as_ref().expect("a leaf exists"))
            .expect("model context")
    }
}

impl Default for Fixture {
    fn default() -> Self {
        Self::new()
    }
}

/// Builds a tool call with the given id, name, and argument text.
pub fn tool_call(id: &str, name: &str, arguments: &str) -> ToolCall {
    ToolCall::new(ToolCallId::new(id).expect("call id"), name, arguments)
}

/// Builds a tool call id.
pub fn call_id(id: &str) -> ToolCallId {
    ToolCallId::new(id).expect("call id")
}

/// Builds an attention id.
pub fn attention_id(id: &str) -> AttentionId {
    AttentionId::new(id).expect("attention id")
}

/// Builds an inline tool output.
pub fn inline_output(text: &str) -> ToolOutput {
    ToolOutput::Inline {
        text: text.to_owned(),
    }
}

/// Builds an image reference naming archived bytes.
pub fn image_ref(reference: &str, mime_type: &str, original_bytes: usize) -> ImageRef {
    ImageRef::new(
        OutputRef::new(reference).expect("output reference"),
        mime_type,
        original_bytes,
    )
    .expect("image reference")
}

/// Builds an externally stored tool output from a large text.
pub fn external_output(text: &str) -> ToolOutput {
    let reference = OutputRef::new("entry:big").expect("output reference");
    ToolOutput::from_text(text.to_owned(), reference, ToolOutputPolicy::default()).0
}

/// Builds an Attention entry kind.
pub fn attention(id: &AttentionId, prompt: &str, kind: AttentionKind) -> EntryKind {
    EntryKind::Attention {
        id: id.clone(),
        prompt: prompt.to_owned(),
        kind,
    }
}

/// Builds an Answer entry kind.
pub fn answer(id: &AttentionId, value: AnswerValue) -> EntryKind {
    EntryKind::Answer {
        attention_id: id.clone(),
        answer: value,
    }
}
