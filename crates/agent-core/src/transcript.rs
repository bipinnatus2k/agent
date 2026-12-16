//! Append-only tree-shaped Transcript entries and model-facing context.

use std::collections::{HashMap, HashSet};

use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize};
use thiserror::Error;

use crate::ids::{AttentionId, EntryId, IdError, OutputRef, RunId, ToolCallId};
use crate::image::{ImageRef, ImageRefError};

/// Default tool output size before it is stored externally.
pub const DEFAULT_LARGE_OUTPUT_THRESHOLD: usize = 64 * 1024;
/// Number of bytes retained in a large tool output preview.
pub const DEFAULT_OUTPUT_PREVIEW_BYTES: usize = 1024;
/// Tokens counted for one image by [`estimate_context_tokens`].
///
/// Context estimation never reads an image's bytes and cannot know how a provider would
/// tokenize an image, so each image counts as this fixed allowance. It is a rough, conservative
/// placeholder rather than a provider measurement; the image's size does not change it.
pub const IMAGE_CONTEXT_TOKEN_ALLOWANCE: usize = 1000;

/// Configures when tool output is stored externally and how much preview is retained.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ToolOutputPolicy {
    large_output_threshold: usize,
    preview_bytes: usize,
}

impl ToolOutputPolicy {
    /// Sets the inline limit and byte limit for a UTF-8-safe preview.
    pub fn new(large_output_threshold: usize, preview_bytes: usize) -> Self {
        Self {
            large_output_threshold,
            preview_bytes,
        }
    }

    /// Returns the maximum output bytes stored inline.
    pub fn large_output_threshold(&self) -> usize {
        self.large_output_threshold
    }

    /// Returns the maximum preview bytes retained in an Entry.
    pub fn preview_bytes(&self) -> usize {
        self.preview_bytes
    }
}

impl Default for ToolOutputPolicy {
    fn default() -> Self {
        Self::new(DEFAULT_LARGE_OUTPUT_THRESHOLD, DEFAULT_OUTPUT_PREVIEW_BYTES)
    }
}

/// An error raised while building or validating a Transcript.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum TranscriptError {
    /// A parent Entry is absent from the Transcript.
    #[error("parent Entry `{0}` does not exist")]
    UnknownParent(EntryId),
    /// The Transcript already has a root Entry.
    #[error("Transcript already has a root Entry `{0}`")]
    MultipleRoots(EntryId),
    /// An Entry id is already in the Transcript.
    #[error("Entry `{0}` already exists")]
    DuplicateEntry(EntryId),
    /// A Run id is already in the Transcript.
    #[error("Run `{0}` already exists")]
    DuplicateRun(RunId),
    /// A Run is not in the Transcript.
    #[error("Run `{0}` does not exist")]
    MissingRun(RunId),
    /// A Run cannot transition from its current state.
    #[error("Run `{run}` cannot transition from {from:?} to {to:?}")]
    InvalidRunTransition {
        run: RunId,
        from: RunStatus,
        to: RunStatus,
    },
    /// A Checkpoint references an Entry outside its active branch.
    #[error("Checkpoint `{checkpoint}` retains Entry `{entry}` outside its active branch")]
    RetainedEntryOffBranch { checkpoint: EntryId, entry: EntryId },
    /// A Checkpoint reference is not an ancestor of the Checkpoint.
    #[error("Checkpoint `{checkpoint}` references Entry `{entry}` outside its ancestor branch")]
    InvalidCheckpointReference { checkpoint: EntryId, entry: EntryId },
    /// A Checkpoint summarizes and retains the same Entry.
    #[error("Checkpoint `{checkpoint}` both summarizes and retains Entry `{entry}`")]
    OverlappingCheckpointReference { checkpoint: EntryId, entry: EntryId },
    /// An Attention is already waiting for an Answer.
    #[error("Attention `{0}` is already waiting for an Answer")]
    AttentionAlreadyOpen(AttentionId),
    /// An Answer does not refer to the active Attention.
    #[error("Answer refers to inactive Attention `{0}`")]
    UnknownAttention(AttentionId),
    /// A Checkpoint contains more than one unresolved Attention.
    #[error("Checkpoint `{0}` retains multiple unresolved Attentions")]
    MultipleAttentions(EntryId),
    /// A tool output exceeds the inline storage limit.
    #[error("tool output is {actual} bytes and exceeds the inline limit of {limit} bytes")]
    OversizedInlineOutput { actual: usize, limit: usize },
    /// An external tool output is not larger than the inline storage limit.
    #[error(
        "external output in Entry `{entry}` is {actual} bytes and does not exceed the inline limit of {limit} bytes"
    )]
    InvalidExternalOutput {
        entry: EntryId,
        actual: usize,
        limit: usize,
    },
    /// A tool result carries an image reference that is not valid.
    #[error("tool result Entry `{entry}` carries an invalid image: {source}")]
    InvalidImage {
        /// The Entry that carries the invalid image.
        entry: EntryId,
        /// The reason the image reference is invalid.
        #[source]
        source: ImageRefError,
    },
    /// An Entry carries images but is not a tool result.
    #[error("Entry `{entry}` carries images but is not a tool result")]
    ImagesOnNonToolResult {
        /// The Entry that carries the images.
        entry: EntryId,
    },
    /// Entry sequence numbers must increase by one.
    #[error("Entry sequence must be {expected}, got {actual}")]
    InvalidSequence { expected: u64, actual: u64 },
    /// A referenced Run is inconsistent with the containing Transcript.
    #[error("Entry `{entry}` refers to an unknown Run `{run}`")]
    UnknownRun { entry: EntryId, run: RunId },
    /// A typed identifier could not be constructed.
    #[error(transparent)]
    InvalidId(#[from] IdError),
    /// A tree contains a cycle or the requested Entry is absent.
    #[error("invalid Transcript branch: {0}")]
    InvalidBranch(String),
}

/// A persistent Run record, including its terminal state when known.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Run {
    id: RunId,
    status: RunStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    started_by: Option<EntryId>,
}

impl RunStatus {
    /// Returns whether a Run may transition into this status from Active.
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Stopped | Self::Failed)
    }
}

impl Run {
    /// Creates a Run with caller-supplied stable identifiers.
    pub fn new(id: RunId, status: RunStatus, started_by: Option<EntryId>) -> Self {
        Self {
            id,
            status,
            started_by,
        }
    }

    /// Returns this Run's identifier.
    pub fn id(&self) -> &RunId {
        &self.id
    }
    /// Returns the current Run status.
    pub fn status(&self) -> RunStatus {
        self.status
    }
    /// Returns the Entry that started this Run, if recorded.
    pub fn started_by(&self) -> Option<&EntryId> {
        self.started_by.as_ref()
    }

    /// Changes the status of this Run; active Runs may transition to a terminal state only.
    pub fn set_status(&mut self, status: RunStatus) -> Result<(), TranscriptError> {
        if self.status == status {
            return Ok(());
        }
        if self.status == RunStatus::Active
            && matches!(
                status,
                RunStatus::Completed | RunStatus::Stopped | RunStatus::Failed
            )
        {
            self.status = status;
            return Ok(());
        }
        Err(TranscriptError::InvalidRunTransition {
            run: self.id.clone(),
            from: self.status,
            to: status,
        })
    }
}

/// The lifecycle state persisted for a Run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    Active,
    Completed,
    Stopped,
    Failed,
    #[serde(other)]
    Unknown,
}

/// A parent reference and sequence number that locate an Entry in the tree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct EntryMeta {
    id: EntryId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    parent_id: Option<EntryId>,
    run_id: RunId,
    sequence: u64,
}

impl EntryMeta {
    /// Creates immutable Entry metadata.
    pub fn new(id: EntryId, parent_id: Option<EntryId>, run_id: RunId, sequence: u64) -> Self {
        Self {
            id,
            parent_id,
            run_id,
            sequence,
        }
    }
    /// Returns the Entry identifier.
    pub fn id(&self) -> &EntryId {
        &self.id
    }
    /// Returns the parent Entry identifier, or `None` for the root.
    pub fn parent_id(&self) -> Option<&EntryId> {
        self.parent_id.as_ref()
    }
    /// Returns the Run identifier.
    pub fn run_id(&self) -> &RunId {
        &self.run_id
    }
    /// Returns the global sequence number.
    pub fn sequence(&self) -> u64 {
        self.sequence
    }
}

/// The durable content of a Transcript Entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", content = "content", rename_all = "snake_case")]
pub enum EntryKind {
    /// A user or other external message.
    UserMessage { text: String },
    /// An assistant response, including any requested tool calls.
    AssistantMessage {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reasoning: Option<String>,
        #[serde(default)]
        tool_calls: Vec<ToolCall>,
    },
    /// A result returned by a Hand tool.
    ///
    /// The result's text lives in `output`. Images returned alongside that text are an optional
    /// list on the Entry itself (see [`Entry::tool_images`]), so this variant keeps its exact
    /// fields while text and images still belong to one result.
    ToolResult {
        call_id: ToolCallId,
        tool_name: String,
        output: ToolOutput,
        #[serde(default)]
        failed: bool,
    },
    /// A Compaction summary of earlier Transcript entries.
    Checkpoint {
        summary: String,
        #[serde(default)]
        summarized_entries: Vec<EntryId>,
        #[serde(default)]
        kept_entries: Vec<EntryId>,
        #[serde(default)]
        turn_context: Option<String>,
    },
    /// A Handoff is a Checkpoint marking work as complete for now.
    Handoff {
        summary: String,
        #[serde(default)]
        summarized_entries: Vec<EntryId>,
        #[serde(default)]
        kept_entries: Vec<EntryId>,
        #[serde(default)]
        turn_context: Option<String>,
    },
    /// A question or approval that requires a human Answer.
    Attention {
        id: AttentionId,
        prompt: String,
        #[serde(default)]
        kind: AttentionKind,
    },
    /// A human Answer to an Attention.
    Answer {
        attention_id: AttentionId,
        answer: AnswerValue,
    },
    /// A Child was spawned from this Conversation.
    ChildSpawned {
        child_id: crate::ids::ConversationId,
        request: String,
    },
    /// A Child reported its result to its Parent.
    ChildReported {
        child_id: crate::ids::ConversationId,
        report: String,
    },
    /// A system or configuration note.
    SystemNote { text: String },
    /// An Entry kind not yet understood by this version, preserved for forward compatibility.
    #[serde(other)]
    Unknown,
}

impl EntryKind {
    /// Creates a tool-result kind without images.
    ///
    /// A result that also carries images is built with [`Entry::new_with_images`] or
    /// [`Entry::tool_result_with_images`]. Images are a sibling list on the Entry rather than a
    /// field of this variant so that the four fields above keep their exact shape for every
    /// caller that constructs or destructures them.
    pub fn tool_result(
        call_id: ToolCallId,
        tool_name: impl Into<String>,
        output: ToolOutput,
        failed: bool,
    ) -> Self {
        Self::ToolResult {
            call_id,
            tool_name: tool_name.into(),
            output,
            failed,
        }
    }
}

/// A model-requested Hand tool invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ToolCall {
    call_id: ToolCallId,
    name: String,
    arguments: String,
}

impl ToolCall {
    /// Creates a tool call preserving its serialized arguments.
    pub fn new(call_id: ToolCallId, name: impl Into<String>, arguments: impl Into<String>) -> Self {
        Self {
            call_id,
            name: name.into(),
            arguments: arguments.into(),
        }
    }
    /// Returns the call identifier.
    pub fn call_id(&self) -> &ToolCallId {
        &self.call_id
    }
    /// Returns the Hand tool name.
    pub fn name(&self) -> &str {
        &self.name
    }
    /// Returns the serialized arguments.
    pub fn arguments(&self) -> &str {
        &self.arguments
    }
}

/// Content of a tool result; large output keeps a preview and external reference.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "storage", rename_all = "snake_case")]
pub enum ToolOutput {
    /// Output small enough to be held in the Transcript.
    Inline { text: String },
    /// Preview stored in the Transcript while full output lives elsewhere.
    External {
        preview: String,
        reference: OutputRef,
        original_bytes: usize,
    },
}

impl ToolOutput {
    /// Stores a result inline or returns its preview and full external payload.
    pub fn from_text(
        text: impl Into<String>,
        reference: OutputRef,
        policy: ToolOutputPolicy,
    ) -> (Self, Option<String>) {
        let text = text.into();
        if text.len() <= policy.large_output_threshold {
            return (Self::Inline { text }, None);
        }
        let original_bytes = text.len();
        let preview = output_preview(&text, &reference, policy.preview_bytes);
        (
            Self::External {
                preview,
                reference,
                original_bytes,
            },
            Some(text),
        )
    }
    /// Returns whether the complete output is stored outside the Transcript.
    pub fn is_external(&self) -> bool {
        matches!(self, Self::External { .. })
    }
    /// Returns the in-Transcript text available to the model.
    pub fn visible_text(&self) -> &str {
        match self {
            Self::Inline { text } => text,
            Self::External { preview, .. } => preview,
        }
    }
}

/// Kind of human Attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AttentionKind {
    #[default]
    Question,
    Approval,
}

/// A human Answer value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum AnswerValue {
    Text(String),
    Approved,
    Rejected,
}

/// One immutable Transcript record.
///
/// An Entry whose kind is a [`EntryKind::ToolResult`] may additionally carry images. They are
/// stored next to the kind, not inside it, so the `ToolResult` variant keeps the exact fields
/// other crates construct and destructure, and so one result can hold text and images together.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Entry {
    meta: EntryMeta,
    kind: EntryKind,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    images: Vec<ImageRef>,
}

impl Entry {
    /// Constructs an Entry without images; insertion into a Transcript validates tree metadata.
    pub fn new(meta: EntryMeta, kind: EntryKind) -> Self {
        Self {
            meta,
            kind,
            images: Vec::new(),
        }
    }

    /// Constructs an Entry that carries images next to its kind.
    ///
    /// Images are a separate optional list rather than a new [`ToolOutput`] variant for two
    /// reasons: a tool result can return text *and* images together (a `read` of an image can
    /// show the image and say what it is), and every existing match on [`ToolOutput`] keeps
    /// compiling and keeps its meaning because `ToolOutput` stays about text. The list is
    /// stored on the Entry rather than inside [`EntryKind::ToolResult`] because other crates
    /// construct and destructure that variant with its exact fields.
    ///
    /// [`Transcript::append`] accepts images only on a tool result and rejects one whose mime
    /// type is malformed; it never drops them silently.
    pub fn new_with_images(meta: EntryMeta, kind: EntryKind, images: Vec<ImageRef>) -> Self {
        Self { meta, kind, images }
    }

    /// Constructs a tool-result Entry that carries images.
    ///
    /// This is the image-carrying counterpart of [`EntryKind::tool_result`]. The images are
    /// stored on the Entry; [`Transcript::append`] validates them.
    pub fn tool_result_with_images(
        meta: EntryMeta,
        call_id: ToolCallId,
        tool_name: impl Into<String>,
        output: ToolOutput,
        images: Vec<ImageRef>,
        failed: bool,
    ) -> Self {
        Self::new_with_images(
            meta,
            EntryKind::tool_result(call_id, tool_name, output, failed),
            images,
        )
    }

    /// Returns immutable Entry metadata.
    pub fn meta(&self) -> &EntryMeta {
        &self.meta
    }
    /// Returns the Entry content.
    pub fn kind(&self) -> &EntryKind {
        &self.kind
    }

    /// Returns the images this tool result returned, in the order the tool produced them.
    ///
    /// Returns an empty slice for an Entry that is not a tool result; [`Transcript::append`]
    /// rejects images on any other kind, so a valid Transcript never has any.
    pub fn tool_images(&self) -> &[ImageRef] {
        match self.kind {
            EntryKind::ToolResult { .. } => &self.images,
            _ => &[],
        }
    }
}

/// An append-only tree of Entries belonging to one Conversation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, JsonSchema)]
pub struct Transcript {
    #[serde(default)]
    runs: Vec<Run>,
    #[serde(default)]
    entries: Vec<Entry>,
    #[serde(skip, default)]
    #[schemars(skip)]
    entry_indexes: HashMap<EntryId, usize>,
    #[serde(skip, default)]
    #[schemars(skip)]
    run_indexes: HashMap<RunId, usize>,
    #[serde(skip, default)]
    #[schemars(skip)]
    pending_attention: HashMap<EntryId, Option<AttentionId>>,
    #[serde(skip, default)]
    #[schemars(skip)]
    has_root: bool,
    #[serde(skip, default)]
    #[schemars(skip)]
    active_run_count: usize,
}

impl<'de> Deserialize<'de> for Transcript {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct SerializedTranscript {
            #[serde(default)]
            runs: Vec<Run>,
            #[serde(default)]
            entries: Vec<Entry>,
        }

        let serialized = SerializedTranscript::deserialize(deserializer)?;
        let mut transcript = Self {
            runs: serialized.runs,
            entries: serialized.entries,
            entry_indexes: HashMap::new(),
            run_indexes: HashMap::new(),
            pending_attention: HashMap::new(),
            has_root: false,
            active_run_count: 0,
        };
        transcript.reindex();
        Ok(transcript)
    }
}

impl Transcript {
    /// Creates an empty Transcript.
    pub fn new() -> Self {
        Self {
            runs: Vec::new(),
            entries: Vec::new(),
            entry_indexes: HashMap::new(),
            run_indexes: HashMap::new(),
            pending_attention: HashMap::new(),
            has_root: false,
            active_run_count: 0,
        }
    }
    /// Returns the Runs in insertion order.
    pub fn runs(&self) -> &[Run] {
        &self.runs
    }
    /// Returns Entries in global append order.
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }
    /// Looks up an Entry by its stable id.
    pub fn entry(&self, id: &EntryId) -> Option<&Entry> {
        self.entry_indexes
            .get(id)
            .map(|index| &self.entries[*index])
    }
    /// Looks up a Run by its stable id.
    pub fn run(&self, id: &RunId) -> Option<&Run> {
        self.run_indexes.get(id).map(|index| &self.runs[*index])
    }
    /// Starts a Run, rejecting duplicate or simultaneous active Runs.
    pub fn add_run(&mut self, run: Run) -> Result<(), TranscriptError> {
        if self.run_indexes.contains_key(&run.id) {
            return Err(TranscriptError::DuplicateRun(run.id));
        }
        if run.status == RunStatus::Active && self.active_run_count > 0 {
            return Err(TranscriptError::InvalidBranch(
                "a Conversation can have only one active Run".to_owned(),
            ));
        }
        let index = self.runs.len();
        self.run_indexes.insert(run.id.clone(), index);
        if run.status == RunStatus::Active {
            self.active_run_count += 1;
        }
        self.runs.push(run);
        Ok(())
    }

    /// Updates a Run through a validated terminal lifecycle transition.
    pub fn finish_run(&mut self, id: &RunId, status: RunStatus) -> Result<(), TranscriptError> {
        let run = self
            .run_indexes
            .get(id)
            .map(|index| &mut self.runs[*index])
            .ok_or_else(|| TranscriptError::MissingRun(id.clone()))?;
        let was_active = run.status == RunStatus::Active;
        run.set_status(status)?;
        if was_active && status.is_terminal() {
            self.active_run_count = self.active_run_count.saturating_sub(1);
        }
        Ok(())
    }
    /// Validates structural relationships in this Transcript after loading persisted JSON.
    pub fn validate(&self) -> Result<(), TranscriptError> {
        let mut run_ids = HashSet::new();
        for run in &self.runs {
            if !run_ids.insert(run.id.clone()) {
                return Err(TranscriptError::DuplicateRun(run.id.clone()));
            }
        }
        if self
            .runs
            .iter()
            .filter(|run| run.status == RunStatus::Active)
            .count()
            > 1
        {
            return Err(TranscriptError::InvalidBranch(
                "multiple active Runs".to_owned(),
            ));
        }
        let mut ids = HashSet::new();
        for (expected, entry) in self.entries.iter().enumerate() {
            if entry.meta.sequence != expected as u64 {
                return Err(TranscriptError::InvalidSequence {
                    expected: expected as u64,
                    actual: entry.meta.sequence,
                });
            }
            validate_entry_images(entry)?;
            if !ids.insert(entry.meta.id.clone()) {
                return Err(TranscriptError::DuplicateEntry(entry.meta.id.clone()));
            }
            if !run_ids.contains(&entry.meta.run_id) {
                return Err(TranscriptError::UnknownRun {
                    entry: entry.meta.id.clone(),
                    run: entry.meta.run_id.clone(),
                });
            }
            if let Some(parent) = &entry.meta.parent_id {
                if self
                    .entry_indexes
                    .get(parent)
                    .is_none_or(|parent_index| *parent_index >= expected)
                {
                    return Err(TranscriptError::UnknownParent(parent.clone()));
                }
                self.validate_entry_attention(entry)?;
                self.validate_checkpoint_references(entry)?;
            } else if matches!(
                entry.kind,
                EntryKind::Checkpoint { .. } | EntryKind::Handoff { .. }
            ) {
                return Err(TranscriptError::InvalidBranch(
                    "a Checkpoint requires a parent Entry".to_owned(),
                ));
            }
        }
        Ok(())
    }

    /// Appends an Entry under the default policy, rejecting oversized inline output.
    pub fn append(&mut self, entry: Entry) -> Result<(), TranscriptError> {
        if let EntryKind::ToolResult {
            output: ToolOutput::Inline { text },
            ..
        } = &entry.kind
            && text.len() > ToolOutputPolicy::default().large_output_threshold
        {
            return Err(TranscriptError::OversizedInlineOutput {
                actual: text.len(),
                limit: ToolOutputPolicy::default().large_output_threshold,
            });
        }
        self.append_with_policy(entry, ToolOutputPolicy::default())
            .map(|_| ())
    }

    /// Appends an Entry, converting oversized inline results into previews and returning full payloads.
    pub fn append_with_policy(
        &mut self,
        mut entry: Entry,
        policy: ToolOutputPolicy,
    ) -> Result<Vec<(OutputRef, String)>, TranscriptError> {
        let expected = self
            .entries
            .last()
            .map_or(0, |previous| previous.meta.sequence.saturating_add(1));
        if entry.meta.sequence != expected {
            return Err(TranscriptError::InvalidSequence {
                expected,
                actual: entry.meta.sequence,
            });
        }
        if self.entry_indexes.contains_key(&entry.meta.id) {
            return Err(TranscriptError::DuplicateEntry(entry.meta.id));
        }
        if let Some(parent) = &entry.meta.parent_id
            && !self.entry_indexes.contains_key(parent)
        {
            return Err(TranscriptError::UnknownParent(parent.clone()));
        }
        if entry.meta.parent_id.is_none() && self.has_root {
            return Err(TranscriptError::MultipleRoots(entry.meta.id.clone()));
        }
        if !self.run_indexes.contains_key(&entry.meta.run_id) {
            return Err(TranscriptError::UnknownRun {
                entry: entry.meta.id,
                run: entry.meta.run_id,
            });
        }
        validate_entry_images(&entry)?;
        if let EntryKind::ToolResult {
            output: ToolOutput::External { original_bytes, .. },
            ..
        } = &entry.kind
            && *original_bytes <= policy.large_output_threshold
        {
            return Err(TranscriptError::InvalidExternalOutput {
                entry: entry.meta.id.clone(),
                actual: *original_bytes,
                limit: policy.large_output_threshold,
            });
        }
        self.validate_checkpoint_references(&entry)?;
        self.validate_entry_attention(&entry)?;
        let mut external_payloads = Vec::new();
        if let EntryKind::ToolResult {
            call_id,
            tool_name,
            output: ToolOutput::Inline { text },
            failed,
        } = &entry.kind
            && text.len() > policy.large_output_threshold
        {
            let call_id = call_id.clone();
            let tool_name = tool_name.clone();
            let failed = *failed;
            let full_text = text.clone();
            let reference = OutputRef::new(format!("entry:{}", entry.meta.id))?;
            let (output, external_text) =
                ToolOutput::from_text(full_text, reference.clone(), policy);
            entry.kind = EntryKind::ToolResult {
                call_id,
                tool_name,
                output,
                failed,
            };
            if let Some(text) = external_text {
                external_payloads.push((reference, text));
            }
        }
        let index = self.entries.len();
        if entry.meta.parent_id.is_none() {
            self.has_root = true;
        }
        self.entry_indexes.insert(entry.meta.id.clone(), index);
        let pending = entry
            .meta
            .parent_id
            .as_ref()
            .and_then(|parent| self.pending_attention.get(parent).cloned())
            .flatten();
        let pending = match &entry.kind {
            EntryKind::Attention { id, .. } => Some(id.clone()),
            EntryKind::Answer { attention_id, .. } if pending.as_ref() == Some(attention_id) => {
                None
            }
            _ => pending,
        };
        self.pending_attention
            .insert(entry.meta.id.clone(), pending);
        self.entries.push(entry);
        Ok(external_payloads)
    }
    fn reindex(&mut self) {
        self.entry_indexes.clear();
        self.run_indexes.clear();
        self.pending_attention.clear();
        self.has_root = false;
        self.active_run_count = 0;
        for (index, run) in self.runs.iter().enumerate() {
            self.run_indexes.insert(run.id.clone(), index);
            self.active_run_count += usize::from(run.status == RunStatus::Active);
        }
        for (index, entry) in self.entries.iter().enumerate() {
            self.entry_indexes.insert(entry.meta.id.clone(), index);
            self.has_root |= entry.meta.parent_id.is_none();
            let pending = entry
                .meta
                .parent_id
                .as_ref()
                .and_then(|parent| self.pending_attention.get(parent).cloned())
                .flatten();
            let pending = match &entry.kind {
                EntryKind::Attention { id, .. } => Some(id.clone()),
                EntryKind::Answer { attention_id, .. }
                    if pending.as_ref() == Some(attention_id) =>
                {
                    None
                }
                _ => pending,
            };
            self.pending_attention
                .insert(entry.meta.id.clone(), pending);
        }
    }

    /// Returns the root-to-leaf branch ending at an Entry, including that Entry.
    pub fn branch(&self, leaf: &EntryId) -> Result<Vec<&Entry>, TranscriptError> {
        let mut branch = Vec::new();
        let mut current = Some(leaf);
        let mut seen = HashSet::new();
        while let Some(id) = current {
            if !seen.insert(id.clone()) {
                return Err(TranscriptError::InvalidBranch(format!(
                    "cycle at Entry `{id}`"
                )));
            }
            let entry = self.entry(id).ok_or_else(|| {
                TranscriptError::InvalidBranch(format!("Entry `{id}` does not exist"))
            })?;
            branch.push(entry);
            current = entry.meta.parent_id.as_ref();
        }
        branch.reverse();
        Ok(branch)
    }
    fn validate_entry_attention(&self, entry: &Entry) -> Result<(), TranscriptError> {
        let pending = entry
            .meta
            .parent_id
            .as_ref()
            .and_then(|parent| self.pending_attention.get(parent))
            .and_then(Option::as_ref);
        if let EntryKind::Attention { id, .. } = &entry.kind
            && pending.is_some()
        {
            return Err(TranscriptError::AttentionAlreadyOpen(id.clone()));
        }
        if let EntryKind::Answer { attention_id, .. } = &entry.kind
            && pending != Some(attention_id)
        {
            return Err(TranscriptError::UnknownAttention(attention_id.clone()));
        }
        Ok(())
    }

    fn validate_checkpoint_references(&self, entry: &Entry) -> Result<(), TranscriptError> {
        let Some((summarized, kept)) = (match &entry.kind {
            EntryKind::Checkpoint {
                summarized_entries,
                kept_entries,
                ..
            }
            | EntryKind::Handoff {
                summarized_entries,
                kept_entries,
                ..
            } => Some((summarized_entries, kept_entries)),
            _ => None,
        }) else {
            return Ok(());
        };
        let parent = entry.meta.parent_id.as_ref().ok_or_else(|| {
            TranscriptError::InvalidBranch("a Checkpoint requires a parent Entry".to_owned())
        })?;
        let parent_index = self
            .entry_indexes
            .get(parent)
            .copied()
            .ok_or_else(|| TranscriptError::UnknownParent(parent.clone()))?;
        for id in summarized.iter().chain(kept.iter()) {
            let Some(referenced_index) = self.entry_indexes.get(id).copied() else {
                return Err(TranscriptError::InvalidCheckpointReference {
                    checkpoint: entry.meta.id.clone(),
                    entry: id.clone(),
                });
            };
            if referenced_index > parent_index
                || !self.is_ancestor_index(parent_index, referenced_index)
            {
                return Err(TranscriptError::InvalidCheckpointReference {
                    checkpoint: entry.meta.id.clone(),
                    entry: id.clone(),
                });
            }
        }
        for id in summarized {
            if kept.contains(id) {
                return Err(TranscriptError::OverlappingCheckpointReference {
                    checkpoint: entry.meta.id.clone(),
                    entry: id.clone(),
                });
            }
        }
        Ok(())
    }

    fn is_ancestor_index(&self, descendant_index: usize, candidate_index: usize) -> bool {
        let mut current_index = descendant_index;
        loop {
            if current_index == candidate_index {
                return true;
            }
            let Some(parent_id) = self.entries[current_index].meta.parent_id.as_ref() else {
                return false;
            };
            let Some(parent_index) = self.entry_indexes.get(parent_id).copied() else {
                return false;
            };
            current_index = parent_index;
        }
    }

    /// Returns all existing leaf Entry ids, including the empty-tree case.
    pub fn leaves(&self) -> Vec<EntryId> {
        let parents: HashSet<&EntryId> = self
            .entries
            .iter()
            .filter_map(|entry| entry.meta.parent_id.as_ref())
            .collect();
        self.entries
            .iter()
            .filter(|entry| !parents.contains(&entry.meta.id))
            .map(|entry| entry.meta.id.clone())
            .collect()
    }
}

impl Default for Transcript {
    fn default() -> Self {
        Self::new()
    }
}

/// A model-facing representation of one Entry in the context window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ContextEntry {
    id: EntryId,
    run_id: RunId,
    kind: EntryKind,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    images: Vec<ImageRef>,
}
impl ContextEntry {
    /// Returns the source Entry identifier.
    pub fn id(&self) -> &EntryId {
        &self.id
    }
    /// Returns the Run identifier.
    pub fn run_id(&self) -> &RunId {
        &self.run_id
    }
    /// Returns the content shown to the model.
    pub fn kind(&self) -> &EntryKind {
        &self.kind
    }
    /// Returns the image references the model is told about, in tool-result order.
    ///
    /// The image bytes stay in the archive. Returns an empty slice for an Entry that is not a
    /// tool result.
    pub fn tool_images(&self) -> &[ImageRef] {
        match self.kind {
            EntryKind::ToolResult { .. } => &self.images,
            _ => &[],
        }
    }
}

/// Entries and Checkpoint forming the model context for a branch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ModelContext {
    entries: Vec<ContextEntry>,
    checkpoint: Option<EntryId>,
    turn_context: Option<String>,
}
impl ModelContext {
    /// Returns the ordered context entries.
    pub fn entries(&self) -> &[ContextEntry] {
        &self.entries
    }
    /// Returns the latest Checkpoint included as context, if any.
    pub fn checkpoint(&self) -> Option<&EntryId> {
        self.checkpoint.as_ref()
    }

    /// Returns separate current-turn context carried by the latest Checkpoint.
    pub fn turn_context(&self) -> Option<&str> {
        self.turn_context.as_deref()
    }
}

/// Builds context using the default tool-output policy from the selected branch.
pub fn build_model_context(
    transcript: &Transcript,
    leaf: &EntryId,
) -> Result<ModelContext, TranscriptError> {
    build_model_context_with_policy(transcript, leaf, ToolOutputPolicy::default())
}

/// Builds context from the latest Checkpoint and retained Entries using a chosen output policy.
pub fn build_model_context_with_policy(
    transcript: &Transcript,
    leaf: &EntryId,
    policy: ToolOutputPolicy,
) -> Result<ModelContext, TranscriptError> {
    let branch = transcript.branch(leaf)?;
    let checkpoint_index = branch.iter().rposition(|entry| {
        matches!(
            entry.kind,
            EntryKind::Checkpoint { .. } | EntryKind::Handoff { .. }
        )
    });
    let checkpoint = checkpoint_index.map(|index| branch[index]);
    let turn_context = checkpoint.and_then(|entry| match &entry.kind {
        EntryKind::Checkpoint { turn_context, .. } | EntryKind::Handoff { turn_context, .. } => {
            turn_context.clone()
        }
        _ => None,
    });
    let mut selected = Vec::new();
    if let (Some(checkpoint), Some(checkpoint_index)) = (checkpoint, checkpoint_index) {
        let retained = match &checkpoint.kind {
            EntryKind::Checkpoint { kept_entries, .. }
            | EntryKind::Handoff { kept_entries, .. } => kept_entries.as_slice(),
            _ => &[],
        };
        let branch_indexes = branch
            .iter()
            .enumerate()
            .map(|(index, entry)| (entry.meta.id.clone(), index))
            .collect::<HashMap<_, _>>();
        let mut retained_indexes = Vec::with_capacity(retained.len());
        for retained_id in retained {
            if retained_id == &checkpoint.meta.id {
                return Err(TranscriptError::InvalidCheckpointReference {
                    checkpoint: checkpoint.meta.id.clone(),
                    entry: retained_id.clone(),
                });
            }
            if !transcript.entry_indexes.contains_key(retained_id) {
                return Err(TranscriptError::InvalidCheckpointReference {
                    checkpoint: checkpoint.meta.id.clone(),
                    entry: retained_id.clone(),
                });
            }
            let Some(retained_index) = branch_indexes.get(retained_id).copied() else {
                return Err(TranscriptError::RetainedEntryOffBranch {
                    checkpoint: checkpoint.meta.id.clone(),
                    entry: retained_id.clone(),
                });
            };
            retained_indexes.push(retained_index);
        }
        retained_indexes.sort_unstable();
        selected.push(checkpoint);
        for retained_index in retained_indexes {
            selected.push(branch[retained_index]);
        }
        selected.extend(branch.iter().skip(checkpoint_index + 1).copied());
    } else {
        selected.extend(branch.iter().copied());
    }
    let mut seen_ids = HashSet::new();
    selected.retain(|entry| seen_ids.insert(entry.meta.id.clone()));
    let mut contexts = Vec::new();
    for entry in selected {
        let kind = match &entry.kind {
            EntryKind::ToolResult {
                call_id,
                tool_name,
                output: ToolOutput::External { original_bytes, .. },
                ..
            } if *original_bytes <= policy.large_output_threshold => {
                return Err(TranscriptError::InvalidExternalOutput {
                    entry: entry.meta.id.clone(),
                    actual: *original_bytes,
                    limit: policy.large_output_threshold,
                });
            }
            EntryKind::ToolResult {
                call_id,
                tool_name,
                output: ToolOutput::Inline { text },
                failed,
            } if text.len() > policy.large_output_threshold => EntryKind::ToolResult {
                call_id: call_id.clone(),
                tool_name: tool_name.clone(),
                output: ToolOutput::from_text(
                    text.clone(),
                    OutputRef::new(format!("entry:{}", entry.meta.id))?,
                    policy,
                )
                .0,
                failed: *failed,
            },
            other => other.clone(),
        };
        contexts.push(ContextEntry {
            id: entry.meta.id.clone(),
            run_id: entry.meta.run_id.clone(),
            kind,
            images: entry.images.clone(),
        });
    }
    Ok(ModelContext {
        entries: contexts,
        checkpoint: checkpoint.map(|entry| entry.meta.id.clone()),
        turn_context,
    })
}

/// Estimates context tokens using an intentionally conservative chars/4 heuristic.
///
/// Every image counts as [`IMAGE_CONTEXT_TOKEN_ALLOWANCE`] tokens on top of that heuristic. The
/// image's bytes are never read or estimated: the allowance is a rough placeholder for what a
/// provider might charge for an image, not a provider-specific measurement.
pub fn estimate_context_tokens(context: &ModelContext) -> usize {
    let chars = context
        .entries
        .iter()
        .fold(0usize, |total, entry| {
            total
                .saturating_add(serialized_visible_size(&entry.kind))
                .saturating_add(entry.id.as_str().chars().count())
                .saturating_add(entry.run_id.as_str().chars().count())
                .saturating_add(24)
        })
        .saturating_add(
            context
                .turn_context
                .as_ref()
                .map_or(0, |text| text.chars().count()),
        );
    let base_tokens = chars.saturating_add(3) / 4;
    let image_tokens = context
        .entries
        .iter()
        .map(|entry| entry.tool_images().len())
        .sum::<usize>()
        .saturating_mul(IMAGE_CONTEXT_TOKEN_ALLOWANCE);
    base_tokens.saturating_add(image_tokens)
}

fn serialized_visible_size(kind: &EntryKind) -> usize {
    match kind {
        EntryKind::UserMessage { text } | EntryKind::SystemNote { text } => text.chars().count(),
        EntryKind::AssistantMessage {
            text,
            reasoning,
            tool_calls,
        } => text
            .chars()
            .count()
            .saturating_add(reasoning.as_ref().map_or(0, |value| value.chars().count()))
            .saturating_add(
                tool_calls
                    .iter()
                    .map(|call| {
                        call.name
                            .chars()
                            .count()
                            .saturating_add(call.arguments.chars().count())
                            .saturating_add(call.call_id.as_str().chars().count())
                            .saturating_add(24)
                    })
                    .sum::<usize>(),
            ),
        EntryKind::ToolResult {
            call_id,
            tool_name,
            output,
            ..
        } => tool_name
            .chars()
            .count()
            .saturating_add(call_id.as_str().chars().count())
            .saturating_add(output.visible_text().chars().count())
            .saturating_add(match output {
                ToolOutput::External { reference, .. } => reference.as_str().chars().count(),
                ToolOutput::Inline { .. } => 0,
            })
            .saturating_add(24),
        EntryKind::Checkpoint {
            summary,
            turn_context,
            ..
        }
        | EntryKind::Handoff {
            summary,
            turn_context,
            ..
        } => summary
            .chars()
            .count()
            .saturating_add(turn_context.as_ref().map_or(0, |text| text.chars().count())),
        EntryKind::Attention { prompt, .. } => prompt.chars().count(),
        EntryKind::Answer { answer, .. } => match answer {
            AnswerValue::Text(text) => text.chars().count(),
            _ => 12,
        },
        EntryKind::ChildSpawned { request, .. } => request.chars().count(),
        EntryKind::ChildReported { report, .. } => report.chars().count(),
        EntryKind::Unknown => 0,
    }
}

/// Returns whether a branch prefix through `leaf` contains compactable history.
pub fn can_compact_branch(
    transcript: &Transcript,
    leaf: &EntryId,
    keep_verbatim: &HashSet<EntryId>,
) -> Result<bool, TranscriptError> {
    let context = build_model_context(transcript, leaf)?;
    let eligible = context
        .entries
        .iter()
        .any(|entry| !keep_verbatim.contains(&entry.id));
    Ok(eligible)
}

/// Maps Entry ids to their global sequence for deterministic context filtering.
pub fn branch_sequence_map(
    transcript: &Transcript,
    leaf: &EntryId,
) -> Result<HashMap<EntryId, u64>, TranscriptError> {
    Ok(transcript
        .branch(leaf)?
        .into_iter()
        .map(|entry| (entry.meta.id.clone(), entry.meta.sequence))
        .collect())
}

/// Checks that an Entry's images are allowed where they are and are individually valid.
///
/// Images belong to a tool result only; anything else would be an Entry that carries data the
/// model cannot interpret, so it is rejected rather than silently ignored. The archive
/// reference itself is an [`OutputRef`], whose type already guarantees a non-empty value, so
/// only the mime type can be malformed.
fn validate_entry_images(entry: &Entry) -> Result<(), TranscriptError> {
    if entry.images.is_empty() {
        return Ok(());
    }
    if !matches!(entry.kind, EntryKind::ToolResult { .. }) {
        return Err(TranscriptError::ImagesOnNonToolResult {
            entry: entry.meta.id.clone(),
        });
    }
    for image in &entry.images {
        image
            .validate()
            .map_err(|source| TranscriptError::InvalidImage {
                entry: entry.meta.id.clone(),
                source,
            })?;
    }
    Ok(())
}

fn output_preview(text: &str, reference: &OutputRef, budget: usize) -> String {
    if budget == 0 {
        return String::new();
    }
    let marker = format!(
        "... [{} bytes omitted; full output: {}] ...",
        text.len(),
        reference
    );
    if marker.len() >= budget {
        return format!(
            "{}{}",
            utf8_prefix(&marker, budget / 2),
            utf8_suffix(&marker, budget - budget / 2)
        );
    }

    let available = budget - marker.len();
    let head_budget = available.div_ceil(2);
    let tail_budget = available - head_budget;
    let head = utf8_prefix(text, head_budget);
    let tail = utf8_suffix(text, tail_budget);
    let omitted_bytes = text
        .len()
        .saturating_sub(head.len().saturating_add(tail.len()));
    let marker = format!("... [{omitted_bytes} bytes omitted; full output: {reference}] ...");
    let preview = format!("{head}{marker}{tail}");
    utf8_prefix(&preview, budget)
}

fn utf8_prefix(text: &str, max_bytes: usize) -> String {
    let mut end = text.len().min(max_bytes);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_owned()
}

fn utf8_suffix(text: &str, max_bytes: usize) -> String {
    let mut start = text.len().saturating_sub(max_bytes);
    while !text.is_char_boundary(start) {
        start += 1;
    }
    text[start..].to_owned()
}
