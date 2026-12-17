//! Helpers that run Plugin hooks at the points the runtime defines.
//!
//! `after_tool` hooks see every ToolResult the runtime is about to record and may replace its
//! output text. `run_end` hooks are notified when a Run reaches a terminal state.
//! `before_request` hooks are notified with the model-visible entries before a model request.

use agent_core::{ContextEntry, ImageRef, RunId, RunStatus, ToolCallId};
use agent_plugin::{Hook, RunEnd, ToolResultView};

/// Applies all `after_tool` hooks in order to a ToolResult's output text.
///
/// Each hook sees the view with the output produced so far (including earlier hooks' changes);
/// the first `Some(text)` replaces the output for later hooks and the final result.
pub fn apply_after_tool_hooks(
    hooks: &[Hook],
    call_id: &ToolCallId,
    tool_name: &str,
    mut output: String,
    failed: bool,
    images: &[ImageRef],
) -> String {
    for hook in hooks {
        let Hook::AfterTool(handler) = hook else {
            continue;
        };
        let view = ToolResultView::new(
            call_id.clone(),
            tool_name.to_owned(),
            output.clone(),
            failed,
        )
        .with_images(images.to_vec());
        if let Some(replacement) = handler(&view) {
            output = replacement;
        }
    }
    output
}

/// Notifies all `run_end` hooks that a Run ended with `status` and `reason`.
pub fn notify_run_end(hooks: &[Hook], run_id: &RunId, status: RunStatus, reason: &str) {
    let notice = RunEnd::new(run_id.clone(), status, reason);
    for hook in hooks {
        if let Hook::RunEnd(handler) = hook {
            handler(&notice);
        }
    }
}

/// Notifies all `before_request` hooks with the model-visible entries.
pub fn notify_before_request(hooks: &[Hook], entries: &[ContextEntry]) {
    for hook in hooks {
        if let Hook::BeforeRequest(handler) = hook {
            handler(entries);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_plugin::Hook;
    use std::sync::{Arc, Mutex};

    fn call_id() -> ToolCallId {
        ToolCallId::new("call-1").expect("id")
    }

    #[test]
    fn after_tool_hooks_chain_in_order() {
        let first = Hook::after_tool(|view| Some(format!("first({})", view.output)));
        let second = Hook::after_tool(|view| Some(format!("second({})", view.output)));
        let output = apply_after_tool_hooks(
            &[first, second],
            &call_id(),
            "shell",
            "raw".to_owned(),
            false,
            &[],
        );
        assert_eq!(output, "second(first(raw))");
    }

    #[test]
    fn after_tool_hook_returning_none_keeps_the_output() {
        let hook = Hook::after_tool(|_| None);
        let output =
            apply_after_tool_hooks(&[hook], &call_id(), "shell", "raw".to_owned(), true, &[]);
        assert_eq!(output, "raw");
    }

    #[test]
    fn run_end_hooks_receive_the_status_and_reason() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_clone = Arc::clone(&seen);
        let hook = Hook::run_end(move |end| {
            seen_clone.lock().expect("lock").push((
                end.run_id.as_str().to_owned(),
                end.status,
                end.reason.clone(),
            ));
        });
        let run_id = RunId::new("r0").expect("id");
        notify_run_end(&[hook], &run_id, RunStatus::Completed, "answered");
        let recorded = seen.lock().expect("lock").clone();
        assert_eq!(
            recorded,
            vec![("r0".to_owned(), RunStatus::Completed, "answered".to_owned())]
        );
    }
}
