#![cfg(feature = "restate-integration")]
//! Integration tests against a real Restate server in a testcontainer.
//!
//! These tests need Docker and are compiled and run only with the `restate-integration` feature:
//!
//! ```text
//! cargo test --manifest-path crates/agent-restate/Cargo.toml --features restate-integration
//! ```
//!
//! Every test starts its own endpoint with a temporary archive directory, a temporary working
//! root, a scripted model (no real model endpoint is ever contacted) and a fresh Restate
//! container through `restate-sdk-testcontainers`.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use agent_archive::Archive;
use agent_core::{AnswerValue, Entry, EntryKind, ToolCall, ToolCallId, Verdict};
use agent_model::{Model, ModelError, ModelReply, ScriptedModel};
use agent_restate::{
    AsksIngressClient, ConversationIngressClient, Deps, FixedModelProvider, PageRequest,
    RuntimeConfig, StatusReply, SubmitInput, endpoint,
};
use restate_sdk::ingress::ReqwestClient;
use restate_sdk::prelude::{Endpoint, HttpServer, Json};
use restate_sdk_testcontainers::{StartedTestEnvironment, TestEnvironment};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::oneshot;

/// When set, the integration tests run against this embedded-restate server binary instead of
/// starting a testcontainer. The binary takes a data-directory argument, prints
/// `INGRESS=<url>` and `ADMIN=<url>` on stdout, and runs until stdin is closed.
const EMBED_SERVER_ENV: &str = "AGENT_RESTATE_EMBED_SERVER";

/// A temporary directory removed on drop.
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let unique = format!(
            "agent-restate-it-{label}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        );
        let path = std::env::temp_dir().join(unique);
        std::fs::create_dir_all(&path).expect("create temp directory");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// The Restate server a test runs against: a testcontainer in Docker, or a separately built
/// embedded server process when `AGENT_RESTATE_EMBED_SERVER` is set. The payloads are held only
/// so they are dropped with the context.
#[allow(dead_code)]
enum TestServer {
    Container(Box<StartedTestEnvironment>),
    Embedded(Box<EmbeddedServer>),
}

/// An embedded Restate server process, its endpoint-server cancellation handle and its data
/// directory. Dropped first among the context's fields, so the process is gone before the temp
/// directories are removed.
struct EmbeddedServer {
    child: Child,
    // Keeping stdin open keeps the server running; dropping it asks the server to stop.
    _stdin: Option<ChildStdin>,
    // Dropping the sender stops the endpoint server task.
    _endpoint_cancel: oneshot::Sender<()>,
    _data_dir: TempDir,
}

impl Drop for EmbeddedServer {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
        // Wait for the process to exit so its data directory can be removed on Windows.
        for _ in 0..400 {
            match self.child.try_wait() {
                Ok(Some(_)) | Err(_) => break,
                Ok(None) => std::thread::sleep(Duration::from_millis(25)),
            }
        }
    }
}

/// One running test environment: endpoint, Restate server, scripted model and temp dirs.
struct TestContext {
    // Dropped first so the server stops before the temp directories disappear.
    _server: TestServer,
    model: Arc<ScriptedModel>,
    client: ReqwestClient,
    _archive_dir: TempDir,
    root_dir: TempDir,
}

/// Starts the embedded server binary, serves the endpoint on a random loopback port and
/// registers it with the server's admin API. Returns the ingress URL to talk to.
async fn start_embedded(binary: &Path, endpoint: Endpoint) -> (TestServer, String) {
    let data_dir = TempDir::new("restate");
    let mut child = Command::new(binary)
        .arg(data_dir.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap_or_else(|error| {
            panic!(
                "could not start embedded Restate server {}: {error}",
                binary.display()
            )
        });
    let stdin = child.stdin.take();
    let stdout = child
        .stdout
        .take()
        .expect("embedded server stdout is piped");
    let mut lines = BufReader::new(stdout).lines();

    let mut ingress = None;
    let mut admin = None;
    while ingress.is_none() || admin.is_none() {
        let line = tokio::time::timeout(Duration::from_secs(180), lines.next_line())
            .await
            .expect("embedded Restate server did not print its addresses in time")
            .expect("read embedded Restate server stdout")
            .expect("embedded Restate server exited before printing its addresses");
        if let Some(url) = line.strip_prefix("INGRESS=") {
            ingress = Some(url.to_owned());
        } else if let Some(url) = line.strip_prefix("ADMIN=") {
            admin = Some(url.to_owned());
        }
    }
    let ingress = ingress.expect("INGRESS line");
    let admin = admin.expect("ADMIN line");

    // Serve the endpoint on a random loopback port.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind the endpoint server");
    let port = listener.local_addr().expect("endpoint address").port();
    let (endpoint_cancel, cancel_rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        HttpServer::new(endpoint)
            .serve_with_cancel(listener, cancel_rx)
            .await;
    });

    // Register the endpoint with the embedded server's admin API.
    let http = reqwest::Client::builder()
        .http2_prior_knowledge()
        .build()
        .expect("build the admin client");
    let payload = serde_json::json!({
        "uri": format!("http://127.0.0.1:{port}/"),
        "additional_headers": null,
        "use_http_11": false,
        "force": false,
        "dry_run": false,
    })
    .to_string();
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let failure = match http
            .post(format!("{admin}/deployments"))
            .header("content-type", "application/json")
            .body(payload.clone())
            .send()
            .await
        {
            Ok(response) if response.status().is_success() => break,
            Ok(response) => {
                let status = response.status();
                let body = response.text().await.unwrap_or_default();
                format!("status {status}: {body}")
            }
            Err(error) => error.to_string(),
        };
        if Instant::now() >= deadline {
            panic!("could not register the endpoint with the embedded server: {failure}");
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }

    let server = TestServer::Embedded(Box::new(EmbeddedServer {
        child,
        _stdin: stdin,
        _endpoint_cancel: endpoint_cancel,
        _data_dir: data_dir,
    }));
    (server, ingress)
}

impl TestContext {
    async fn start(
        replies: Vec<Result<ModelReply, ModelError>>,
        configure: impl FnOnce(&mut RuntimeConfig),
    ) -> Self {
        let archive_dir = TempDir::new("archive");
        let root_dir = TempDir::new("root");
        let mut config = RuntimeConfig::for_tests(
            archive_dir.path().to_path_buf(),
            root_dir.path().to_path_buf(),
            "test",
        )
        .expect("test configuration");
        configure(&mut config);
        let archive = Arc::new(Archive::open(archive_dir.path()).expect("open archive"));
        let scripted = Arc::new(ScriptedModel::new(replies));
        let model: Arc<dyn Model> = scripted.clone();
        let provider = FixedModelProvider::new(model);
        let deps = Arc::new(Deps::new(config, archive, Arc::new(provider)));
        let endpoint = endpoint(deps);
        let (server, ingress_url) = match std::env::var_os(EMBED_SERVER_ENV) {
            Some(binary) => start_embedded(Path::new(&binary), endpoint).await,
            None => {
                let environment = TestEnvironment::new()
                    .start(endpoint)
                    .await
                    .expect("start Restate test environment");
                let ingress_url = environment.ingress_url();
                (TestServer::Container(Box::new(environment)), ingress_url)
            }
        };
        let client = ReqwestClient::connect(ingress_url.parse().expect("parse ingress url"))
            .expect("connect ingress client");
        Self {
            _server: server,
            model: scripted,
            client,
            _archive_dir: archive_dir,
            root_dir,
        }
    }
}

/// Polls the Conversation's shared `entries` handler until `predicate` accepts the entries.
async fn wait_for_entries(
    ctx: &TestContext,
    key: &str,
    predicate: impl Fn(&[Entry]) -> bool,
) -> Vec<Entry> {
    let client = ConversationIngressClient::from_client(ctx.client.clone(), key);
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let page = client
            .entries(Json(PageRequest {
                from_sequence: 0,
                limit: 500,
            }))
            .call()
            .await
            .expect("entries call")
            .into_body()
            .expect("entries body")
            .into_inner();
        if predicate(&page.entries) {
            return page.entries;
        }
        if Instant::now() >= deadline {
            let kinds = page
                .entries
                .iter()
                .map(|entry| entry.kind().clone())
                .collect::<Vec<_>>();
            panic!("timed out waiting for entries; got {kinds:?}");
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// Polls the shared `status` handler until `predicate` accepts the reply.
async fn wait_for_status(
    ctx: &TestContext,
    key: &str,
    predicate: impl Fn(&StatusReply) -> bool,
) -> StatusReply {
    let client = ConversationIngressClient::from_client(ctx.client.clone(), key);
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let reply = client
            .status()
            .call()
            .await
            .expect("status call")
            .into_body()
            .expect("status body")
            .into_inner();
        if predicate(&reply) {
            return reply;
        }
        if Instant::now() >= deadline {
            panic!("timed out waiting for status; last reply: {reply:?}");
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// Submits one Input through ingress and returns the acknowledgement.
async fn submit(ctx: &TestContext, key: &str, input: SubmitInput) -> agent_restate::SubmitAck {
    ConversationIngressClient::from_client(ctx.client.clone(), key)
        .submit(Json(input))
        .call()
        .await
        .expect("submit call")
        .into_body()
        .expect("submit body")
        .into_inner()
}

/// Polls the global `Asks` list until `predicate` accepts it.
async fn wait_for_asks(
    ctx: &TestContext,
    predicate: impl Fn(&[agent_restate::AskRecord]) -> bool,
) -> Vec<agent_restate::AskRecord> {
    let client = AsksIngressClient::from_client(ctx.client.clone(), "global");
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let asks = client
            .list()
            .call()
            .await
            .expect("asks list call")
            .into_body()
            .expect("asks list body")
            .into_inner();
        if predicate(&asks) {
            return asks;
        }
        if Instant::now() >= deadline {
            panic!("timed out waiting for Asks; last list: {asks:?}");
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

fn call_id_of(value: &str) -> ToolCallId {
    ToolCallId::new(value).expect("call id")
}

fn tool_call(call_id_value: &str, name: &str, arguments: &str) -> ToolCall {
    ToolCall::new(call_id_of(call_id_value), name, arguments)
}

#[tokio::test]
async fn message_gets_a_text_answer_and_the_run_completes() {
    let ctx = TestContext::start(vec![Ok(ModelReply::text("hello back"))], |_| {}).await;

    let ack = submit(
        &ctx,
        "me",
        SubmitInput::Message {
            text: "hi".to_owned(),
            steer: false,
        },
    )
    .await;
    assert!(ack.accepted);
    assert!(ack.started);
    assert!(ack.run_id.is_some());

    let entries = wait_for_entries(&ctx, "me", |entries| {
        entries.iter().any(|entry| {
            matches!(
                entry.kind(),
                EntryKind::AssistantMessage { text, .. } if text == "hello back"
            )
        })
    })
    .await;
    assert!(matches!(
        entries[0].kind(),
        EntryKind::UserMessage { text } if text == "hi"
    ));
    assert!(matches!(
        entries[1].kind(),
        EntryKind::AssistantMessage { text, .. } if text == "hello back"
    ));

    let status = wait_for_status(&ctx, "me", |status| status.status == "idle").await;
    assert_eq!(status.text, "idle");

    let requests = ctx.model.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].tools().len(), 11);
    assert!(
        requests[0]
            .system()
            .contains(&format!("Working root: {}", ctx.root_dir.path().display()))
    );
    assert_eq!(requests[0].messages().len(), 1);
    assert_eq!(requests[0].messages()[0].text(), Some("hi"));
}

#[tokio::test]
async fn hand_tool_result_comes_back_to_the_next_model_request() {
    let ctx = TestContext::start(
        vec![
            Ok(ModelReply::tool_calls(vec![tool_call(
                "call-shell",
                "shell",
                r#"{"command":"echo hello"}"#,
            )])),
            Ok(ModelReply::text("done")),
        ],
        |_| {},
    )
    .await;

    let ack = submit(
        &ctx,
        "me",
        SubmitInput::Message {
            text: "run the shell".to_owned(),
            steer: false,
        },
    )
    .await;
    assert!(ack.started);

    let entries = wait_for_entries(&ctx, "me", |entries| {
        entries.iter().any(|entry| {
            matches!(
                entry.kind(),
                EntryKind::AssistantMessage { text, .. } if text == "done"
            )
        })
    })
    .await;
    let tool_result = entries
        .iter()
        .find_map(|entry| match entry.kind() {
            EntryKind::ToolResult {
                call_id,
                tool_name,
                output,
                failed,
            } if call_id == &call_id_of("call-shell") => {
                Some((tool_name.clone(), output.visible_text().to_owned(), *failed))
            }
            _ => None,
        })
        .expect("shell tool result entry");
    assert_eq!(tool_result.0, "shell");
    assert!(
        !tool_result.2,
        "the shell call succeeded: {}",
        tool_result.1
    );
    assert!(
        tool_result.1.contains("hello"),
        "tool result contains the command output: {}",
        tool_result.1
    );

    wait_for_status(&ctx, "me", |status| status.status == "idle").await;

    let requests = ctx.model.requests();
    assert_eq!(requests.len(), 2);
    let tool_messages = requests[1]
        .messages()
        .iter()
        .filter_map(|message| message.as_tool_result())
        .collect::<Vec<_>>();
    assert_eq!(tool_messages.len(), 1);
    assert_eq!(tool_messages[0].call_id(), &call_id_of("call-shell"));
    assert!(
        tool_messages[0].text().contains("hello"),
        "the model saw the command output: {}",
        tool_messages[0].text()
    );
    assert!(!tool_messages[0].failed());
}

#[tokio::test]
async fn ask_raises_an_attention_and_the_answer_triggers_the_next_step() {
    let ctx = TestContext::start(
        vec![
            Ok(ModelReply::tool_calls(vec![tool_call(
                "call-ask",
                "ask",
                r#"{"question":"Which colour?","kind":"question"}"#,
            )])),
            Ok(ModelReply::text("blue is nice")),
        ],
        |_| {},
    )
    .await;

    submit(
        &ctx,
        "me",
        SubmitInput::Message {
            text: "ask me something".to_owned(),
            steer: false,
        },
    )
    .await;

    let entries = wait_for_entries(&ctx, "me", |entries| {
        entries
            .iter()
            .any(|entry| matches!(entry.kind(), EntryKind::Attention { .. }))
    })
    .await;
    let attention_id = entries
        .iter()
        .find_map(|entry| match entry.kind() {
            EntryKind::Attention { id, prompt, .. } => {
                assert_eq!(prompt, "Which colour?");
                Some(id.clone())
            }
            _ => None,
        })
        .expect("attention entry");

    // The Attention is registered in the global Asks list.
    let asks = wait_for_asks(&ctx, |asks| {
        asks.iter()
            .any(|ask| ask.conversation == "me" && ask.attention_id == attention_id)
    })
    .await;
    assert_eq!(asks.len(), 1);
    assert_eq!(asks[0].prompt, "Which colour?");

    let status = wait_for_status(&ctx, "me", |status| status.status == "waiting_human").await;
    assert_eq!(
        status
            .pending_attention
            .as_ref()
            .map(|attention| attention.id.clone()),
        Some(attention_id.clone())
    );

    let ack = submit(
        &ctx,
        "me",
        SubmitInput::Answer {
            attention_id: attention_id.clone(),
            value: AnswerValue::Text("blue".to_owned()),
        },
    )
    .await;
    assert!(ack.accepted);

    let entries = wait_for_entries(&ctx, "me", |entries| {
        entries.iter().any(|entry| {
            matches!(
                entry.kind(),
                EntryKind::AssistantMessage { text, .. } if text == "blue is nice"
            )
        })
    })
    .await;
    assert!(entries.iter().any(|entry| {
        matches!(
            entry.kind(),
            EntryKind::Answer { attention_id: answered, answer }
                if answered == &attention_id && answer == &AnswerValue::Text("blue".to_owned())
        )
    }));
    let ask_result = entries
        .iter()
        .find_map(|entry| match entry.kind() {
            EntryKind::ToolResult {
                call_id,
                tool_name,
                output,
                failed,
            } if call_id == &call_id_of("call-ask") => {
                Some((tool_name.clone(), output.visible_text().to_owned(), *failed))
            }
            _ => None,
        })
        .expect("ask tool result");
    assert_eq!(ask_result.0, "ask");
    assert!(!ask_result.2);
    assert_eq!(ask_result.1, "blue");

    let requests = ctx.model.requests();
    assert_eq!(requests.len(), 2);
    assert!(
        requests[1]
            .messages()
            .iter()
            .filter_map(|message| message.as_tool_result())
            .any(|result| result.call_id() == &call_id_of("call-ask") && result.text() == "blue")
    );

    wait_for_asks(&ctx, |asks| asks.is_empty()).await;
    wait_for_status(&ctx, "me", |status| status.status == "idle").await;
}

#[tokio::test]
async fn approval_gated_shell_runs_only_after_the_human_approves() {
    let ctx = TestContext::start(
        vec![
            Ok(ModelReply::tool_calls(vec![tool_call(
                "call-approval",
                "shell",
                r#"{"command":"echo approved > approved.txt"}"#,
            )])),
            Ok(ModelReply::text("approved and done")),
        ],
        |config| {
            config.permissions =
                agent_core::RuleSet::new(Vec::new(), Verdict::Ask).expect("ask-all rules");
        },
    )
    .await;

    submit(
        &ctx,
        "me",
        SubmitInput::Message {
            text: "write the file".to_owned(),
            steer: false,
        },
    )
    .await;

    let entries = wait_for_entries(&ctx, "me", |entries| {
        entries
            .iter()
            .any(|entry| matches!(entry.kind(), EntryKind::Attention { .. }))
    })
    .await;
    let (attention_id, prompt) = entries
        .iter()
        .find_map(|entry| match entry.kind() {
            EntryKind::Attention { id, prompt, kind } => {
                assert_eq!(*kind, agent_core::AttentionKind::Approval);
                Some((id.clone(), prompt.clone()))
            }
            _ => None,
        })
        .expect("approval attention");
    assert!(prompt.contains("Allow `shell`"));
    // Nothing was dispatched before the approval.
    assert!(
        !entries
            .iter()
            .any(|entry| matches!(entry.kind(), EntryKind::ToolResult { .. })),
        "no tool result may exist before the approval"
    );

    let ack = submit(
        &ctx,
        "me",
        SubmitInput::Answer {
            attention_id,
            value: AnswerValue::Approved,
        },
    )
    .await;
    assert!(ack.accepted);

    let entries = wait_for_entries(&ctx, "me", |entries| {
        entries.iter().any(|entry| {
            matches!(
                entry.kind(),
                EntryKind::AssistantMessage { text, .. } if text == "approved and done"
            )
        })
    })
    .await;
    let shell_result = entries
        .iter()
        .find_map(|entry| match entry.kind() {
            EntryKind::ToolResult {
                call_id,
                tool_name,
                output,
                failed,
            } if call_id == &call_id_of("call-approval") => {
                Some((tool_name.clone(), output.visible_text().to_owned(), *failed))
            }
            _ => None,
        })
        .expect("approved shell tool result");
    assert_eq!(shell_result.0, "shell");
    assert!(
        !shell_result.2,
        "the approved call succeeded: {}",
        shell_result.1
    );
    assert!(shell_result.1.contains("exit code: 0"));
    assert!(
        ctx.root_dir.path().join("approved.txt").is_file(),
        "the approved command created the file in the conversation root"
    );

    wait_for_status(&ctx, "me", |status| status.status == "idle").await;
    assert_eq!(ctx.model.requests().len(), 2);
}

#[tokio::test]
async fn compaction_replaces_the_window_with_a_checkpoint() {
    let ctx = TestContext::start(
        vec![
            Ok(ModelReply::text("first answer")),
            Ok(ModelReply::tool_calls(vec![tool_call(
                "call-compact",
                "compact",
                r#"{"keep":"keep the fact X","handoff":false}"#,
            )])),
            Ok(ModelReply::text("summary of X")),
            Ok(ModelReply::text("after compact")),
        ],
        |_| {},
    )
    .await;

    submit(
        &ctx,
        "me",
        SubmitInput::Message {
            text: "remember X".to_owned(),
            steer: false,
        },
    )
    .await;
    wait_for_entries(&ctx, "me", |entries| {
        entries.iter().any(|entry| {
            matches!(
                entry.kind(),
                EntryKind::AssistantMessage { text, .. } if text == "first answer"
            )
        })
    })
    .await;
    wait_for_status(&ctx, "me", |status| status.status == "idle").await;

    submit(
        &ctx,
        "me",
        SubmitInput::Message {
            text: "continue and compact".to_owned(),
            steer: false,
        },
    )
    .await;

    let entries = wait_for_entries(&ctx, "me", |entries| {
        entries.iter().any(|entry| {
            matches!(
                entry.kind(),
                EntryKind::AssistantMessage { text, .. } if text == "after compact"
            )
        })
    })
    .await;

    // The archive keeps every entry; nothing was deleted.
    assert!(entries.iter().any(|entry| {
        matches!(entry.kind(), EntryKind::UserMessage { text } if text == "remember X")
    }));
    assert!(entries.iter().any(|entry| {
        matches!(entry.kind(), EntryKind::AssistantMessage { text, .. } if text == "first answer")
    }));
    let compact_result = entries
        .iter()
        .find_map(|entry| match entry.kind() {
            EntryKind::ToolResult {
                call_id,
                tool_name,
                output,
                failed,
            } if call_id == &call_id_of("call-compact") => {
                Some((tool_name.clone(), output.visible_text().to_owned(), *failed))
            }
            _ => None,
        })
        .expect("compact tool result");
    assert_eq!(compact_result.0, "compact");
    assert!(!compact_result.2);
    assert!(
        compact_result.1.contains("into a checkpoint"),
        "compact result reports what happened: {}",
        compact_result.1
    );
    let checkpoint = entries
        .iter()
        .find_map(|entry| match entry.kind() {
            EntryKind::Checkpoint {
                summary,
                summarized_entries,
                kept_entries,
                ..
            } => Some((
                summary.clone(),
                summarized_entries.clone(),
                kept_entries.clone(),
            )),
            _ => None,
        })
        .expect("checkpoint entry");
    assert_eq!(checkpoint.0, "summary of X");
    assert!(!checkpoint.1.is_empty());
    assert!(checkpoint.2.is_empty());
    // The checkpoint follows the compact call's result in the archive.
    let compact_result_position = entries
        .iter()
        .position(|entry| {
            matches!(
                entry.kind(),
                EntryKind::ToolResult { call_id, .. } if call_id == &call_id_of("call-compact")
            )
        })
        .expect("compact result position");
    let checkpoint_position = entries
        .iter()
        .position(|entry| matches!(entry.kind(), EntryKind::Checkpoint { .. }))
        .expect("checkpoint position");
    assert!(compact_result_position < checkpoint_position);

    wait_for_status(&ctx, "me", |status| status.status == "idle").await;

    let requests = ctx.model.requests();
    assert_eq!(requests.len(), 4);
    // Request 2 (index 2) is the summarizer call.
    assert!(requests[2].tools().is_empty());
    let summary_input = requests[2].messages()[0].text().expect("summary input");
    assert!(summary_input.contains("keep the fact X"));
    assert!(summary_input.contains("remember X"));
    // Request 3 (index 3) is the think after compaction: only the checkpoint summary is visible.
    assert_eq!(requests[3].messages().len(), 1);
    let context_text = requests[3].messages()[0].text().expect("summary message");
    assert!(context_text.contains("summary of X"));
    assert!(!context_text.contains("remember X"));
}

#[tokio::test]
async fn an_attention_times_out_and_records_the_configured_answer() {
    let ctx = TestContext::start(
        vec![
            Ok(ModelReply::tool_calls(vec![tool_call(
                "call-ask-timeout",
                "ask",
                r#"{"question":"Which colour?","kind":"question"}"#,
            )])),
            Ok(ModelReply::text("the answer was rejected")),
        ],
        |config| {
            config.ask_timeout = Some(Duration::from_millis(400));
            config.ask_on_timeout = agent_restate::TimeoutAnswer::Reject;
        },
    )
    .await;

    submit(
        &ctx,
        "me",
        SubmitInput::Message {
            text: "ask me something".to_owned(),
            steer: false,
        },
    )
    .await;

    let entries = wait_for_entries(&ctx, "me", |entries| {
        entries.iter().any(|entry| {
            matches!(
                entry.kind(),
                EntryKind::AssistantMessage { text, .. } if text == "the answer was rejected"
            )
        })
    })
    .await;
    assert!(
        entries.iter().any(|entry| matches!(
            entry.kind(),
            EntryKind::Answer { answer, .. } if answer == &AnswerValue::Rejected
        )),
        "the timed-out attention records the configured Rejected answer"
    );
    let ask_result = entries
        .iter()
        .find_map(|entry| match entry.kind() {
            EntryKind::ToolResult {
                call_id,
                output,
                failed,
                ..
            } if call_id == &call_id_of("call-ask-timeout") => {
                Some((output.visible_text().to_owned(), *failed))
            }
            _ => None,
        })
        .expect("ask tool result");
    assert!(!ask_result.1);
    assert!(
        ask_result.0.contains("timed out"),
        "the tool result says the attention timed out: {}",
        ask_result.0
    );
    assert_eq!(ctx.model.requests().len(), 2);
    wait_for_asks(&ctx, |asks| asks.is_empty()).await;
    wait_for_status(&ctx, "me", |status| status.status == "idle").await;
}

#[tokio::test]
async fn an_approval_times_out_with_the_hand_timeout_answer() {
    let ctx = TestContext::start(
        vec![
            Ok(ModelReply::tool_calls(vec![tool_call(
                "call-approval-timeout",
                "shell",
                r#"{"command":"echo should-not-run > never.txt"}"#,
            )])),
            Ok(ModelReply::text("approval timed out")),
        ],
        |config| {
            config.permissions =
                agent_core::RuleSet::new(Vec::new(), Verdict::Ask).expect("ask-all rules");
            config.ask_timeout = Some(Duration::from_millis(400));
            config.hand_timeout_answer = agent_restate::TimeoutAnswer::Deny;
        },
    )
    .await;

    submit(
        &ctx,
        "me",
        SubmitInput::Message {
            text: "write the file".to_owned(),
            steer: false,
        },
    )
    .await;

    let entries = wait_for_entries(&ctx, "me", |entries| {
        entries.iter().any(|entry| {
            matches!(
                entry.kind(),
                EntryKind::AssistantMessage { text, .. } if text == "approval timed out"
            )
        })
    })
    .await;
    assert!(
        !ctx.root_dir.path().join("never.txt").exists(),
        "the timed-out approval must not run the command"
    );
    let shell_result = entries
        .iter()
        .find_map(|entry| match entry.kind() {
            EntryKind::ToolResult {
                call_id,
                output,
                failed,
                ..
            } if call_id == &call_id_of("call-approval-timeout") => {
                Some((output.visible_text().to_owned(), *failed))
            }
            _ => None,
        })
        .expect("approval tool result");
    assert!(shell_result.1);
    assert!(
        shell_result.0.contains("timed out") && shell_result.0.contains("denied"),
        "the tool result records the timeout and the deny answer: {}",
        shell_result.0
    );
    wait_for_asks(&ctx, |asks| asks.is_empty()).await;
    wait_for_status(&ctx, "me", |status| status.status == "idle").await;
}
