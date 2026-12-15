//! Pure Run status and Input routing decisions.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::ids::{AttentionId, ConversationId, ToolCallId};
use crate::transcript::{AnswerValue, EntryKind, RunStatus, Transcript};

/// A non-persistent Input delivered to a Conversation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", content = "content", rename_all = "snake_case")]
pub enum Input {
    /// A user or caller message with an optional explicit Steer request.
    Message {
        text: String,
        #[serde(default)]
        steer: bool,
    },
    /// A Hand tool result returned as a new Input.
    ToolResult {
        call_id: ToolCallId,
        tool_name: String,
        output: String,
        #[serde(default)]
        failed: bool,
    },
    /// A Child report returned to its Parent as an Input.
    ChildReport {
        child_id: ConversationId,
        report: String,
    },
    /// A human Answer associated with an Attention.
    Answer {
        attention_id: AttentionId,
        value: AnswerValue,
    },
    /// A timer tick that triggers another Step.
    Timer { name: String },
}

/// The next lifecycle state inferred from a Transcript branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StepStatus {
    Idle,
    Running,
    WaitingOnHands,
    WaitingOnChild,
    WaitingOnHuman,
    Failed,
    #[serde(other)]
    Unknown,
}

/// How an incoming Input relates to a currently active Run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum InputRouting {
    NewRun,
    ContinueRun,
    Steer,
    FollowUp,
    #[serde(other)]
    Unknown,
}

/// Determines whether a branch is idle, active, waiting, or failed.
pub fn decide_step_status(
    transcript: &Transcript,
    leaf: Option<&crate::ids::EntryId>,
) -> StepStatus {
    let Some(leaf) = leaf else {
        let active_run = transcript
            .runs()
            .iter()
            .find(|run| run.status() == RunStatus::Active);
        if let Some(active_run) = active_run {
            if let Some(candidate) = transcript
                .leaves()
                .into_iter()
                .filter_map(|leaf| transcript.branch(&leaf).ok().map(|branch| (leaf, branch)))
                .filter(|(_, branch)| {
                    branch
                        .iter()
                        .any(|entry| entry.meta().run_id() == active_run.id())
                })
                .max_by_key(|(_, branch)| {
                    branch
                        .last()
                        .map(|entry| entry.meta().sequence())
                        .unwrap_or(0)
                })
                .map(|(leaf, _)| leaf)
            {
                return decide_step_status(transcript, Some(&candidate));
            }
            return StepStatus::Running;
        }
        return latest_run_status(transcript);
    };
    let Ok(branch) = transcript.branch(leaf) else {
        return StepStatus::Failed;
    };
    let latest_entry_run = branch.last().map(|entry| entry.meta().run_id().clone());
    let latest_attention = branch
        .iter()
        .rev()
        .find_map(|entry| match entry.kind() {
            EntryKind::Attention { id, .. } => Some((id.clone(), entry.meta().run_id().clone())),
            _ => None,
        })
        .filter(|(_, run_id)| Some(run_id) == latest_entry_run.as_ref());
    let latest_answer = branch
        .iter()
        .rev()
        .find_map(|entry| match entry.kind() {
            EntryKind::Answer { attention_id, .. } => {
                Some((attention_id.clone(), entry.meta().run_id().clone()))
            }
            _ => None,
        })
        .filter(|(_, run_id)| Some(run_id) == latest_entry_run.as_ref());
    let active_run = branch
        .iter()
        .rev()
        .find_map(|entry| transcript.run(entry.meta().run_id()))
        .filter(|run| run.status() == RunStatus::Active);
    if let Some((attention_id, attention_run)) = latest_attention {
        let answer_matches = latest_answer.is_some_and(|(answered_id, answer_run)| {
            answered_id == attention_id && answer_run == attention_run
        });
        if !answer_matches {
            return StepStatus::WaitingOnHuman;
        }
        if active_run.is_none() || active_run.is_some_and(|run| run.id() != &attention_run) {
            return latest_run_status(transcript);
        }
    }
    let active_run = active_run.or_else(|| {
        transcript
            .runs()
            .iter()
            .rev()
            .find(|run| run.status() == RunStatus::Active)
    });
    let Some(active_run) = active_run else {
        return latest_run_status(transcript);
    };
    if let Some(terminal) = branch.iter().rev().find(|entry| {
        entry.meta().run_id() == active_run.id()
            && matches!(entry.kind(), EntryKind::Handoff { .. })
    }) {
        let _ = terminal;
        return StepStatus::Idle;
    }
    let active_branch_entries = branch
        .iter()
        .filter(|entry| entry.meta().run_id() == active_run.id())
        .collect::<Vec<_>>();
    let mut requested = std::collections::HashSet::new();
    let mut returned = std::collections::HashSet::new();
    let mut pending_children = std::collections::HashSet::new();
    for entry in active_branch_entries {
        match entry.kind() {
            EntryKind::AssistantMessage { tool_calls, .. } => {
                requested.extend(tool_calls.iter().map(|call| call.call_id().clone()));
            }
            EntryKind::ToolResult { call_id, .. } => {
                returned.insert(call_id.clone());
            }
            EntryKind::ChildSpawned { child_id, .. } => {
                pending_children.insert(child_id.clone());
            }
            EntryKind::ChildReported { child_id, .. } => {
                pending_children.remove(child_id);
            }
            _ => {}
        }
    }
    if requested.iter().any(|call_id| !returned.contains(call_id)) {
        StepStatus::WaitingOnHands
    } else if !pending_children.is_empty() {
        StepStatus::WaitingOnChild
    } else {
        StepStatus::Running
    }
}

/// Routes an Input as a new Run, continuation, Steer, or Follow-up.
pub fn route_input(status: StepStatus, input: &Input) -> InputRouting {
    if matches!(
        status,
        StepStatus::WaitingOnHuman | StepStatus::WaitingOnChild
    ) {
        return match input {
            Input::Answer { .. } if status == StepStatus::WaitingOnHuman => {
                InputRouting::ContinueRun
            }
            Input::ChildReport { .. } if status == StepStatus::WaitingOnChild => {
                InputRouting::ContinueRun
            }
            Input::ToolResult { .. } | Input::Timer { .. } => InputRouting::ContinueRun,
            Input::Message { .. } | Input::Answer { .. } | Input::ChildReport { .. } => {
                InputRouting::FollowUp
            }
        };
    }
    if !matches!(status, StepStatus::Running | StepStatus::WaitingOnHands) {
        return InputRouting::NewRun;
    }
    match input {
        Input::Message { steer: true, .. } => InputRouting::Steer,
        Input::Message { steer: false, .. } => InputRouting::FollowUp,
        Input::ToolResult { .. }
        | Input::ChildReport { .. }
        | Input::Timer { .. }
        | Input::Answer { .. } => InputRouting::ContinueRun,
    }
}

fn latest_run_status(transcript: &Transcript) -> StepStatus {
    match transcript.runs().last().map(|run| run.status()) {
        Some(RunStatus::Active) => StepStatus::Running,
        Some(RunStatus::Failed | RunStatus::Unknown) => StepStatus::Failed,
        Some(RunStatus::Completed | RunStatus::Stopped) | None => StepStatus::Idle,
    }
}
