//! The `HandWorker` service: executes one Hand tool call and reports the result back.
//!
//! A Conversation never performs outside-world work in its own handler. It dispatches one
//! [`ToolRunRequest`] to this service and returns; the worker looks up the Hand tool, runs it
//! against a local [`LocalHand`] through a [`ToolContext`], stores any returned image in the
//! archive and sends a [`SubmitInput::ToolResult`](crate::SubmitInput::ToolResult) back to the
//! Conversation.
//!
//! # Journaling
//!
//! The whole tool execution runs inside one `ctx.run`, whose result is journaled by Restate.
//! The tool closure converts every Hand failure into an ordinary failed tool result, so the
//! closure itself always returns `Ok`; a later handler retry replays the journaled result
//! instead of running the command again. A crash before the journal entry is committed can still
//! re-run the command (at-least-once execution), which is the documented limit of this design.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use agent_archive::Archive;
use agent_core::{ConversationId, ImageRef};
use agent_hand::{
    ExecOutput, ExecRequest, ExecStatus, Hand, LocalHand, ReadFileRequest, ReadImageRequest,
    WriteFileRequest,
};
use agent_plugin::{
    HandOutput, HandWork, ImageBytes, ToolCallRequest, ToolCallResponse, ToolContext, ToolError,
};
use async_trait::async_trait;
use restate_sdk::prelude::*;
use tokio_util::sync::CancellationToken;

use crate::conversation::ConversationClient;
use crate::deps::Deps;
use crate::protocol::{SubmitInput, ToolRunRequest};

/// The `HandWorker` service, bound once into the endpoint with the shared [`Deps`].
pub struct HandWorker {
    deps: Arc<Deps>,
}

impl HandWorker {
    /// Creates the worker with the shared runtime dependencies.
    pub fn new(deps: Arc<Deps>) -> Self {
        Self { deps }
    }
}

#[service]
impl HandWorker {
    /// Runs one Hand tool call and sends its result to the requesting Conversation.
    ///
    /// Returns `Ok(())` once the result has been sent (or a failed result has been sent for an
    /// unknown tool). A failure of the tool itself is reported as a failed
    /// [`SubmitInput::ToolResult`], never as a handler error.
    #[handler]
    async fn run_tool(&self, ctx: Context<'_>, request: Json<ToolRunRequest>) -> HandlerResult<()> {
        let request = request.into_inner();
        let conversation = ConversationId::new(request.conversation.clone())
            .map_err(|error| TerminalError::new(error.to_string()))?;

        let response = execute_hand_tool(&ctx, &self.deps, &request).await;

        let submit = SubmitInput::ToolResult {
            call_id: request.call_id,
            tool_name: request.tool_name,
            output: response.output,
            failed: response.failed,
            images: response.images,
        };
        ctx.object_client::<ConversationClient>(conversation.as_str())
            .submit(Json(submit))
            .send();
        Ok(())
    }
}

/// Executes one Hand tool call, journaling the work in `ctx.run`.
async fn execute_hand_tool(
    ctx: &Context<'_>,
    deps: &Arc<Deps>,
    request: &ToolRunRequest,
) -> ToolCallResponse {
    let Some(tool) = deps.hand_tool(&request.tool_name) else {
        return ToolCallResponse::failure(format!("unknown hand tool `{}`", request.tool_name));
    };
    let profile = deps.config().agent_profile(&request.conversation);
    let root = profile.root_path(request.root.as_deref());
    let max_hand_seconds = profile.max_hand_seconds;
    let call = ToolCallRequest::new(
        request.call_id.clone(),
        request.tool_name.clone(),
        request.arguments.clone(),
    );
    let deps_for_tool = Arc::clone(deps);
    let outcome = ctx
        .run(move || {
            let tool = Arc::clone(&tool);
            let call = call.clone();
            let root = root.clone();
            let deps_for_tool = Arc::clone(&deps_for_tool);
            async move {
                let tool_context = LocalToolContext {
                    deps: deps_for_tool,
                    root,
                    max_hand_seconds,
                };
                let response = match tool.execute(call, &tool_context).await {
                    Ok(response) => response,
                    Err(error) => ToolCallResponse::failure(error.to_string()),
                };
                Ok::<_, HandlerError>(Json(response))
            }
        })
        .name("hand-tool")
        .retry_policy(RunRetryPolicy::new().max_attempts(1))
        .await;
    match outcome {
        Ok(Json(response)) => response,
        Err(error) => ToolCallResponse::failure(error.to_string()),
    }
}

/// The [`ToolContext`] used inside the HandWorker's journaled tool execution.
///
/// It has no Restate context: the whole execution is journaled by the enclosing `ctx.run`.
/// `run_in_hand` builds a [`LocalHand`] rooted at the Conversation's working root and maps every
/// [`HandWork`] onto the corresponding `agent-hand` operation.
struct LocalToolContext {
    deps: Arc<Deps>,
    root: PathBuf,
    max_hand_seconds: u64,
}

#[async_trait]
impl ToolContext for LocalToolContext {
    async fn run_in_hand(&self, work: HandWork) -> Result<HandOutput, ToolError> {
        let config = self.deps.config();
        let hand = match LocalHand::with_shell(self.root.clone(), config.shell.clone()) {
            Ok(hand) => hand,
            Err(error) => {
                return Ok(HandOutput::failure(format!(
                    "the hand root is not usable: {error}"
                )));
            }
        };
        let cancel = CancellationToken::new();
        match work {
            HandWork::Exec {
                command,
                cwd,
                timeout_seconds,
            } => {
                let timeout = timeout_seconds.unwrap_or(self.max_hand_seconds).max(1);
                let mut request =
                    ExecRequest::shell_line(command).timeout(Duration::from_secs(timeout));
                if let Some(cwd) = cwd {
                    request = request.cwd(cwd);
                }
                match hand.exec(request, cancel).await {
                    Ok(output) => Ok(HandOutput::new(
                        format_exec_output(&output),
                        !output.succeeded(),
                    )),
                    Err(error) => Ok(HandOutput::failure(error.to_string())),
                }
            }
            HandWork::ReadFile { path } => {
                let request = ReadFileRequest {
                    path: PathBuf::from(path),
                    lines: None,
                };
                match hand.read_file(request).await {
                    Ok(content) => Ok(HandOutput::success(content.text)),
                    Err(error) => Ok(HandOutput::failure(error.to_string())),
                }
            }
            HandWork::ReadImage { path } => {
                let request = ReadImageRequest {
                    path: PathBuf::from(path),
                };
                match hand.read_image(request).await {
                    Ok(content) => {
                        let text = format!(
                            "`{}` is an image of type {} ({} bytes)",
                            content.path.display(),
                            content.mime_type,
                            content.bytes.len()
                        );
                        match ImageBytes::new(content.mime_type, content.bytes) {
                            Ok(image) => Ok(HandOutput::success(text).with_image(image)),
                            Err(error) => Ok(HandOutput::failure(error.to_string())),
                        }
                    }
                    Err(error) => Ok(HandOutput::failure(error.to_string())),
                }
            }
            HandWork::WriteFile { path, content } => {
                let request = WriteFileRequest {
                    path: PathBuf::from(path),
                    contents: content,
                    create_parents: true,
                };
                match hand.write_file(request).await {
                    Ok(outcome) => Ok(HandOutput::success(format!(
                        "wrote {} bytes to {}{}",
                        outcome.bytes_written,
                        outcome.path.display(),
                        if outcome.created { " (created)" } else { "" }
                    ))),
                    Err(error) => Ok(HandOutput::failure(error.to_string())),
                }
            }
            HandWork::EditFile { path, old, new } => {
                let request = agent_hand::EditFileRequest {
                    path: PathBuf::from(path),
                    old,
                    new,
                    replace_all: false,
                };
                match hand.edit_file(request).await {
                    Ok(outcome) => Ok(HandOutput::success(format!(
                        "replaced {} occurrence(s) in {}",
                        outcome.replacements,
                        outcome.path.display()
                    ))),
                    Err(error) => Ok(HandOutput::failure(error.to_string())),
                }
            }
        }
    }

    async fn store_image(&self, image: ImageBytes) -> Result<ImageRef, ToolError> {
        let reference = Archive::content_reference(image.data())
            .map_err(|error| ToolError::image(error.to_string()))?;
        self.deps
            .archive()
            .store_blob(&reference, image.data())
            .map_err(|error| ToolError::image(error.to_string()))?;
        ImageRef::new(reference, image.mime_type(), image.original_bytes())
            .map_err(|error| ToolError::image(error.to_string()))
    }
}

/// Formats an [`ExecOutput`] into the informative text shown to the model.
///
/// Always reports how the command ended and its exit code when it exited, followed by stdout and
/// stderr when non-empty.
pub(crate) fn format_exec_output(output: &ExecOutput) -> String {
    let mut parts: Vec<String> = Vec::new();
    match output.status {
        ExecStatus::Completed => {
            let code = output
                .exit_code
                .map_or_else(|| "none".to_owned(), |code| code.to_string());
            parts.push(format!("exit code: {code}"));
        }
        ExecStatus::TimedOut => parts.push("timed out".to_owned()),
        ExecStatus::Cancelled => parts.push("cancelled".to_owned()),
    }
    if !output.stdout.text.is_empty() {
        parts.push(output.stdout.text.clone());
    }
    if !output.stderr.text.is_empty() {
        parts.push(format!("stderr:\n{}", output.stderr.text));
    }
    if output.stdout.truncated || output.stderr.truncated {
        parts.push("(output truncated)".to_owned());
    }
    parts.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RuntimeConfig;
    use crate::deps::FixedModelProvider;
    use agent_hand::{CapturedOutput, LocalHand, ShellChoice};
    use agent_plugin::ToolContext;

    fn temp_directory(label: &str) -> PathBuf {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let unique = format!(
            "agent-restate-hand-{label}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        );
        let path = std::env::temp_dir().join(unique);
        std::fs::create_dir_all(&path).expect("temp dir");
        path
    }

    fn deps_for(root: &std::path::Path) -> Arc<Deps> {
        let archive = Arc::new(Archive::open(root.join("archive")).expect("archive"));
        let config = RuntimeConfig::for_tests(root.join("archive"), root, "test").expect("config");
        Arc::new(Deps::new(
            config,
            archive,
            Arc::new(FixedModelProvider::new(Arc::new(
                agent_model::ScriptedModel::new(Vec::new()),
            ))),
        ))
    }

    #[test]
    fn exec_output_text_reports_exit_code_and_streams() {
        let completed = ExecOutput::completed(2, "out\n", "err\n");
        let text = format_exec_output(&completed);
        assert_eq!(text, "exit code: 2\nout\n\nstderr:\nerr\n");
        assert!(!completed.succeeded());

        let empty = ExecOutput::completed(0, "", "");
        assert_eq!(format_exec_output(&empty), "exit code: 0");
        assert!(empty.succeeded());

        let timed_out = ExecOutput {
            status: ExecStatus::TimedOut,
            exit_code: None,
            stdout: CapturedOutput::default(),
            stderr: CapturedOutput::default(),
            elapsed_ms: 1000,
        };
        assert_eq!(format_exec_output(&timed_out), "timed out");
        assert!(timed_out.interrupted());

        let truncated = ExecOutput {
            status: ExecStatus::Completed,
            exit_code: Some(0),
            stdout: CapturedOutput {
                text: "part".to_owned(),
                total_bytes: 10,
                truncated: true,
                truncated_at_bytes: Some(4),
            },
            stderr: CapturedOutput::default(),
            elapsed_ms: 1,
        };
        assert!(format_exec_output(&truncated).contains("(output truncated)"));
    }

    #[tokio::test]
    async fn local_context_writes_and_reads_files_in_the_root() {
        let root = temp_directory("files");
        let deps = deps_for(&root);
        let context = LocalToolContext {
            deps,
            root: root.clone(),
            max_hand_seconds: 600,
        };
        let write = context
            .run_in_hand(HandWork::WriteFile {
                path: "nested/notes.txt".to_owned(),
                content: "hello\n".to_owned(),
            })
            .await
            .expect("write");
        assert!(!write.failed, "write failed: {}", write.text);
        let read = context
            .run_in_hand(HandWork::ReadFile {
                path: "nested/notes.txt".to_owned(),
            })
            .await
            .expect("read");
        assert!(!read.failed, "read failed: {}", read.text);
        assert_eq!(read.text, "hello\n");
        let missing = context
            .run_in_hand(HandWork::ReadFile {
                path: "absent.txt".to_owned(),
            })
            .await
            .expect("read missing");
        assert!(missing.failed);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn local_context_reads_and_stores_an_image() {
        let root = temp_directory("image");
        let deps = deps_for(&root);
        let png = vec![0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
        std::fs::write(root.join("pic.png"), &png).expect("write png");
        let context = LocalToolContext {
            deps: Arc::clone(&deps),
            root: root.clone(),
            max_hand_seconds: 600,
        };
        let output = context
            .run_in_hand(HandWork::ReadImage {
                path: "pic.png".to_owned(),
            })
            .await
            .expect("read image");
        assert!(!output.failed);
        let image = output.image.expect("image bytes");
        assert_eq!(image.mime_type(), "image/png");
        assert_eq!(image.data(), png.as_slice());
        let reference = context.store_image(image).await.expect("store image");
        assert_eq!(reference.mime_type(), "image/png");
        assert_eq!(reference.original_bytes(), png.len());
        let stored = deps
            .archive()
            .load_blob(reference.reference())
            .expect("load blob")
            .expect("blob present");
        assert_eq!(stored, png);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn shell_choice_can_be_used_by_local_hand_constructor() {
        // Compile-time sanity that LocalHand and ShellChoice are reachable for the worker.
        let root = temp_directory("construct");
        let hand = LocalHand::with_shell(&root, ShellChoice::Auto).expect("hand");
        assert_eq!(hand.shell_choice(), &ShellChoice::Auto);
        let _ = std::fs::remove_dir_all(&root);
    }
}
