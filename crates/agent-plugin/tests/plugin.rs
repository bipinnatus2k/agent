//! Public-interface tests for the plugin seam.

use std::sync::{Arc, Mutex};

use agent_core::{ImageRef, OutputRef, RunId, RunStatus, ToolCallId, Verdict};
use agent_plugin::{
    HandOutput, HandWork, Hook, HookKind, HookVerdict, ImageBytes, ImageBytesError, Plugin,
    PromptSection, PromptSlot, Registry, RunEnd, Tool, ToolCallRequest, ToolCallResponse,
    ToolContext, ToolError, ToolKind, ToolResultView, combine_verdicts, hook_verdict_to_verdict,
};
use async_trait::async_trait;

fn call_id(value: &str) -> ToolCallId {
    ToolCallId::new(value).expect("test call id is valid")
}

fn run_id(value: &str) -> RunId {
    RunId::new(value).expect("test run id is valid")
}

fn image_ref(reference: &str, mime_type: &str, original_bytes: usize) -> ImageRef {
    let reference = OutputRef::new(reference).expect("test output reference is valid");
    ImageRef::new(reference, mime_type, original_bytes).expect("test image reference is valid")
}

fn png_bytes() -> ImageBytes {
    ImageBytes::new(
        "image/png",
        vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a],
    )
    .expect("test image bytes are valid")
}

struct StubTool {
    name: &'static str,
    description: &'static str,
}

fn stub_tool(name: &'static str, description: &'static str) -> Arc<dyn Tool> {
    Arc::new(StubTool { name, description })
}

#[async_trait]
impl Tool for StubTool {
    fn name(&self) -> &str {
        self.name
    }

    fn description(&self) -> &str {
        self.description
    }

    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {},
            "additionalProperties": false
        })
    }

    fn kind(&self) -> ToolKind {
        ToolKind::Brain
    }

    async fn execute(
        &self,
        _call: ToolCallRequest,
        _ctx: &dyn ToolContext,
    ) -> Result<ToolCallResponse, ToolError> {
        Ok(ToolCallResponse::success(format!("{} ran", self.name)))
    }
}

struct TestPlugin {
    name: String,
    tools: Vec<Arc<dyn Tool>>,
    sections: Vec<PromptSection>,
    hooks: Vec<Hook>,
}

impl TestPlugin {
    fn named(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            tools: Vec::new(),
            sections: Vec::new(),
            hooks: Vec::new(),
        }
    }

    fn with_tool(mut self, tool: Arc<dyn Tool>) -> Self {
        self.tools.push(tool);
        self
    }

    fn with_section(mut self, slot: PromptSlot, text: &str) -> Self {
        self.sections.push(PromptSection::new(slot, text));
        self
    }

    fn with_hook(mut self, hook: Hook) -> Self {
        self.hooks.push(hook);
        self
    }
}

impl Plugin for TestPlugin {
    fn name(&self) -> &str {
        &self.name
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        self.tools.clone()
    }

    fn prompt_sections(&self) -> Vec<PromptSection> {
        self.sections.clone()
    }

    fn hooks(&self) -> Vec<Hook> {
        self.hooks.clone()
    }
}

#[test]
fn install_with_the_same_name_replaces_the_earlier_plugin() {
    let registry = Registry::new();
    registry.install(Arc::new(
        TestPlugin::named("demo").with_tool(stub_tool("old", "the old tool")),
    ));
    registry.install(Arc::new(
        TestPlugin::named("demo").with_tool(stub_tool("new", "the new tool")),
    ));

    assert_eq!(registry.names(), vec!["demo".to_owned()]);
    let installed = registry.get("demo").expect("demo is installed");
    let tools = installed.tools();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].name(), "new");
    assert_eq!(tools[0].description(), "the new tool");
}

#[test]
fn uninstall_removes_the_plugin() {
    let registry = Registry::new();
    registry.install(Arc::new(
        TestPlugin::named("demo").with_tool(stub_tool("search", "demo search")),
    ));

    registry.uninstall("demo");

    assert!(registry.get("demo").is_none());
    assert!(registry.names().is_empty());
    let resolved = registry.resolve(&["demo".to_owned()]);
    assert!(resolved.tools().is_empty());
    assert_eq!(resolved.missing(), ["demo".to_owned()].as_slice());
}

#[test]
fn resolve_skips_missing_names_and_still_returns_the_others() {
    let registry = Registry::new();
    registry.install(Arc::new(
        TestPlugin::named("alpha").with_tool(stub_tool("search", "alpha search")),
    ));
    registry.install(Arc::new(
        TestPlugin::named("beta").with_section(PromptSlot::Instructions, "follow beta"),
    ));

    let resolved = registry.resolve(&["alpha".to_owned(), "ghost".to_owned(), "beta".to_owned()]);

    assert_eq!(resolved.missing(), ["ghost".to_owned()].as_slice());
    let tools = resolved.tools();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].name(), "search");
    assert_eq!(tools[0].description(), "alpha search");
    let sections = resolved.prompt_sections();
    assert_eq!(sections.len(), 1);
    assert_eq!(sections[0].text, "follow beta");
}

#[test]
fn a_later_plugins_same_named_tool_wins() {
    let registry = Registry::new();
    registry.install(Arc::new(
        TestPlugin::named("alpha").with_tool(stub_tool("search", "alpha search")),
    ));
    registry.install(Arc::new(
        TestPlugin::named("beta")
            .with_tool(stub_tool("search", "beta search"))
            .with_tool(stub_tool("fetch", "beta fetch")),
    ));

    let resolved = registry.resolve(&["alpha".to_owned(), "beta".to_owned()]);
    let tools = resolved.tools();
    let names: Vec<&str> = tools.iter().map(|tool| tool.name()).collect();
    assert_eq!(names, vec!["search", "fetch"]);
    assert_eq!(tools[0].description(), "beta search");
    assert_eq!(tools[1].description(), "beta fetch");

    let reversed = registry.resolve(&["beta".to_owned(), "alpha".to_owned()]);
    assert_eq!(reversed.tools()[0].description(), "alpha search");
}

#[test]
fn hooks_and_prompt_sections_follow_plugin_order() {
    let log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let alpha_log = Arc::clone(&log);
    let beta_log = Arc::clone(&log);
    let registry = Registry::new();
    registry.install(Arc::new(
        TestPlugin::named("alpha")
            .with_hook(Hook::before_tool(move |_call| {
                alpha_log.lock().expect("log").push("alpha".to_owned());
                HookVerdict::Continue
            }))
            .with_section(PromptSlot::Preamble, "alpha preamble"),
    ));
    registry.install(Arc::new(
        TestPlugin::named("beta")
            .with_hook(Hook::before_tool(move |_call| {
                beta_log.lock().expect("log").push("beta".to_owned());
                HookVerdict::Continue
            }))
            .with_section(PromptSlot::Instructions, "beta instructions")
            .with_section(PromptSlot::Environment, "beta environment"),
    ));

    let resolved = registry.resolve(&["alpha".to_owned(), "beta".to_owned()]);
    let hooks = resolved.hooks();
    assert_eq!(hooks.len(), 2);
    let call = ToolCallRequest::new(call_id("call-1"), "search", "{}");
    for hook in &hooks {
        let Hook::BeforeTool(handler) = hook else {
            panic!("expected a before_tool hook");
        };
        handler(&call);
    }
    assert_eq!(
        log.lock().expect("log").as_slice(),
        ["alpha".to_owned(), "beta".to_owned()].as_slice()
    );

    let sections = resolved.prompt_sections();
    let texts: Vec<&str> = sections
        .iter()
        .map(|section| section.text.as_str())
        .collect();
    assert_eq!(
        texts,
        vec!["alpha preamble", "beta instructions", "beta environment"]
    );
    assert_eq!(sections[0].slot, PromptSlot::Preamble);
    assert_eq!(sections[1].slot, PromptSlot::Instructions);
    assert_eq!(sections[2].slot, PromptSlot::Environment);
}

#[test]
fn a_resolution_is_a_hot_reload_snapshot() {
    let registry = Registry::new();
    registry.install(Arc::new(
        TestPlugin::named("alpha").with_tool(stub_tool("search", "alpha search")),
    ));
    let early = registry.resolve(&["alpha".to_owned()]);
    assert_eq!(early.tools()[0].description(), "alpha search");

    registry.install(Arc::new(
        TestPlugin::named("alpha").with_tool(stub_tool("search", "beta search")),
    ));

    // The work that already resolved keeps seeing the plugin object it received.
    assert_eq!(early.tools()[0].description(), "alpha search");
    // New work resolves again and sees the replacement.
    let late = registry.resolve(&["alpha".to_owned()]);
    assert_eq!(late.tools()[0].description(), "beta search");
    assert_eq!(
        registry.get("alpha").expect("installed").tools()[0].description(),
        "beta search"
    );
}

#[test]
fn selecting_the_same_plugin_twice_resolves_it_once() {
    let registry = Registry::new();
    registry.install(Arc::new(
        TestPlugin::named("solo")
            .with_tool(stub_tool("search", "solo search"))
            .with_hook(Hook::after_tool(|_| None)),
    ));

    let resolved = registry.resolve(&["solo".to_owned(), "solo".to_owned()]);

    assert_eq!(resolved.tools().len(), 1);
    assert_eq!(resolved.hooks().len(), 1);
    assert!(resolved.missing().is_empty());
}

#[test]
fn combine_verdicts_takes_the_stricter_verdict_and_fails_closed() {
    let verdicts = [Verdict::Auto, Verdict::Ask, Verdict::Deny, Verdict::Unknown];
    for configured in verdicts {
        for from_plugin in verdicts {
            let expected = match (configured, from_plugin) {
                (Verdict::Auto, Verdict::Auto) => Verdict::Auto,
                (Verdict::Auto, Verdict::Ask)
                | (Verdict::Ask, Verdict::Auto)
                | (Verdict::Ask, Verdict::Ask) => Verdict::Ask,
                _ => Verdict::Deny,
            };
            assert_eq!(
                combine_verdicts(configured, from_plugin),
                expected,
                "configured {configured:?}, plugin {from_plugin:?}"
            );
        }
    }
}

#[test]
fn hook_verdicts_map_to_verdicts_only_when_they_decide() {
    assert_eq!(hook_verdict_to_verdict(&HookVerdict::Continue), None);
    assert_eq!(
        hook_verdict_to_verdict(&HookVerdict::Rewrite("{}".to_owned())),
        None
    );
    assert_eq!(
        hook_verdict_to_verdict(&HookVerdict::Ask("may I?".to_owned())),
        Some(Verdict::Ask)
    );
    assert_eq!(
        hook_verdict_to_verdict(&HookVerdict::Deny("no".to_owned())),
        Some(Verdict::Deny)
    );

    assert_eq!(combine_verdicts(Verdict::Auto, Verdict::Ask), Verdict::Ask);
    assert_eq!(combine_verdicts(Verdict::Ask, Verdict::Deny), Verdict::Deny);
    assert_eq!(
        combine_verdicts(Verdict::Deny, Verdict::Auto),
        Verdict::Deny
    );
}

#[test]
fn a_before_tool_deny_carries_its_reason_and_maps_to_deny() {
    let registry = Registry::new();
    registry.install(Arc::new(TestPlugin::named("guard").with_hook(
        Hook::before_tool(|call| {
            if call.arguments.contains("rm -rf") {
                HookVerdict::Deny("destructive commands are refused".to_owned())
            } else {
                HookVerdict::Continue
            }
        }),
    )));
    let resolved = registry.resolve(&["guard".to_owned()]);
    let hooks = resolved.hooks();
    let Hook::BeforeTool(handler) = &hooks[0] else {
        panic!("expected a before_tool hook");
    };

    let denied = handler(&ToolCallRequest::new(
        call_id("call-1"),
        "shell",
        r#"{"command":"rm -rf /"}"#,
    ));
    assert_eq!(
        denied,
        HookVerdict::Deny("destructive commands are refused".to_owned())
    );
    let HookVerdict::Deny(reason) = &denied else {
        panic!("expected a Deny verdict");
    };
    assert_eq!(reason, "destructive commands are refused");
    assert_eq!(hook_verdict_to_verdict(&denied), Some(Verdict::Deny));
    assert_eq!(
        combine_verdicts(Verdict::Auto, Verdict::Deny),
        Verdict::Deny
    );

    let allowed = handler(&ToolCallRequest::new(
        call_id("call-2"),
        "shell",
        r#"{"command":"ls"}"#,
    ));
    assert_eq!(allowed, HookVerdict::Continue);
}

#[test]
fn an_after_tool_hook_can_rewrite_the_output_text() {
    let registry = Registry::new();
    registry.install(Arc::new(TestPlugin::named("redact").with_hook(
        Hook::after_tool(|result| {
            if result.output.contains("api_key=sk-123") {
                Some(result.output.replace("sk-123", "[redacted]"))
            } else {
                None
            }
        }),
    )));
    let resolved = registry.resolve(&["redact".to_owned()]);
    let hooks = resolved.hooks();
    assert_eq!(hooks[0].kind(), HookKind::AfterTool);
    let Hook::AfterTool(handler) = &hooks[0] else {
        panic!("expected an after_tool hook");
    };

    let rewritten = handler(&ToolResultView::new(
        call_id("call-1"),
        "fetch",
        "token api_key=sk-123",
        false,
    ))
    .expect("the hook rewrites the output");
    assert_eq!(rewritten, "token api_key=[redacted]");

    let untouched = handler(&ToolResultView::new(
        call_id("call-2"),
        "fetch",
        "nothing secret",
        false,
    ));
    assert_eq!(untouched, None);
}

#[test]
fn a_before_request_hook_is_notified_and_a_run_end_hook_sees_the_reason() {
    let notices = Arc::new(Mutex::new(0usize));
    let before = Arc::clone(&notices);
    let seen: Arc<Mutex<Option<(RunStatus, String)>>> = Arc::new(Mutex::new(None));
    let end_seen = Arc::clone(&seen);
    let registry = Registry::new();
    registry.install(Arc::new(
        TestPlugin::named("observer")
            .with_hook(Hook::before_request(move |entries| {
                assert!(entries.is_empty());
                *before.lock().expect("notices") += 1;
            }))
            .with_hook(Hook::run_end(move |end| {
                *end_seen.lock().expect("run end") = Some((end.status, end.reason.clone()));
            })),
    ));

    let resolved = registry.resolve(&["observer".to_owned()]);
    let hooks = resolved.hooks();
    assert_eq!(hooks.len(), 2);
    for hook in &hooks {
        match hook {
            Hook::BeforeRequest(handler) => handler(&[]),
            Hook::RunEnd(handler) => handler(&RunEnd::new(
                run_id("run-1"),
                RunStatus::Failed,
                "the shell vanished",
            )),
            _ => panic!("unexpected hook kind"),
        }
    }

    assert_eq!(*notices.lock().expect("notices"), 1);
    let observed = seen.lock().expect("run end").clone();
    assert_eq!(
        observed,
        Some((RunStatus::Failed, "the shell vanished".to_owned()))
    );
}

struct RunCommandTool;

#[async_trait]
impl Tool for RunCommandTool {
    fn name(&self) -> &str {
        "run_command"
    }

    fn description(&self) -> &str {
        "Runs a shell command in the Conversation's Hand."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "command": { "type": "string" },
                "cwd": { "type": "string" }
            },
            "required": ["command"],
            "additionalProperties": false
        })
    }

    fn kind(&self) -> ToolKind {
        ToolKind::Hand
    }

    async fn execute(
        &self,
        call: ToolCallRequest,
        ctx: &dyn ToolContext,
    ) -> Result<ToolCallResponse, ToolError> {
        let arguments = call.parse_arguments::<serde_json::Value>()?;
        let command = arguments
            .get("command")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                ToolError::invalid_arguments(self.name(), "missing string field `command`")
            })?;
        let cwd = arguments
            .get("cwd")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned);
        let output = ctx
            .run_in_hand(HandWork::Exec {
                command: command.to_owned(),
                cwd,
                timeout_seconds: Some(30),
            })
            .await?;
        Ok(output.into())
    }
}

struct ReadImageTool;

#[async_trait]
impl Tool for ReadImageTool {
    fn name(&self) -> &str {
        "read_image"
    }

    fn description(&self) -> &str {
        "Reads an image file in the Conversation's Hand."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" }
            },
            "required": ["path"],
            "additionalProperties": false
        })
    }

    fn kind(&self) -> ToolKind {
        ToolKind::Hand
    }

    async fn execute(
        &self,
        call: ToolCallRequest,
        ctx: &dyn ToolContext,
    ) -> Result<ToolCallResponse, ToolError> {
        let arguments = call.parse_arguments::<serde_json::Value>()?;
        let path = arguments
            .get("path")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                ToolError::invalid_arguments(self.name(), "missing string field `path`")
            })?;
        let HandOutput {
            text,
            failed,
            image,
        } = ctx
            .run_in_hand(HandWork::ReadImage {
                path: path.to_owned(),
            })
            .await?;
        let mut response = ToolCallResponse::new(text, failed);
        if let Some(image) = image {
            let reference = ctx.store_image(image).await?;
            response = response.with_images(vec![reference]);
        }
        Ok(response)
    }
}

struct RecordingContext {
    recorded: Mutex<Vec<HandWork>>,
    stored: Mutex<Vec<ImageBytes>>,
    output: HandOutput,
}

impl RecordingContext {
    fn recording(output: HandOutput) -> Self {
        Self {
            recorded: Mutex::new(Vec::new()),
            stored: Mutex::new(Vec::new()),
            output,
        }
    }

    fn recorded(&self) -> Vec<HandWork> {
        self.recorded.lock().expect("recorded work").clone()
    }

    fn stored(&self) -> Vec<ImageBytes> {
        self.stored.lock().expect("stored images").clone()
    }
}

#[async_trait]
impl ToolContext for RecordingContext {
    async fn run_in_hand(&self, work: HandWork) -> Result<HandOutput, ToolError> {
        self.recorded.lock().expect("recorded work").push(work);
        Ok(self.output.clone())
    }

    async fn store_image(&self, image: ImageBytes) -> Result<ImageRef, ToolError> {
        let index = {
            let mut stored = self.stored.lock().expect("stored images");
            stored.push(image.clone());
            stored.len() - 1
        };
        let reference = OutputRef::new(format!("archive-{index}"))
            .map_err(|error| ToolError::image(format!("invalid test reference: {error}")))?;
        ImageRef::new(reference, image.mime_type(), image.original_bytes())
            .map_err(|error| ToolError::image(error.to_string()))
    }
}

#[tokio::test]
async fn a_hand_tool_runs_its_work_through_the_context() {
    let context = RecordingContext::recording(HandOutput::success("hello from the Hand\n"));
    let request = ToolCallRequest::new(
        call_id("call-1"),
        "run_command",
        r#"{"command":"echo hello","cwd":"work"}"#,
    );

    let response = RunCommandTool
        .execute(request, &context)
        .await
        .expect("the tool runs");

    assert_eq!(RunCommandTool.kind(), ToolKind::Hand);
    assert_eq!(response.output, "hello from the Hand\n");
    assert!(!response.failed);
    assert_eq!(
        context.recorded(),
        vec![HandWork::Exec {
            command: "echo hello".to_owned(),
            cwd: Some("work".to_owned()),
            timeout_seconds: Some(30),
        }]
    );
}

#[tokio::test]
async fn a_failed_hand_outcome_becomes_a_failed_tool_response() {
    let context = RecordingContext::recording(HandOutput::failure("exit code 1"));
    let request = ToolCallRequest::new(call_id("call-1"), "run_command", r#"{"command":"false"}"#);

    let response = RunCommandTool
        .execute(request, &context)
        .await
        .expect("the tool runs");

    assert!(response.failed);
    assert_eq!(response.output, "exit code 1");
}

#[tokio::test]
async fn invalid_arguments_are_reported_as_a_tool_error() {
    let context = RecordingContext::recording(HandOutput::success("unused"));
    let request = ToolCallRequest::new(call_id("call-1"), "run_command", r#"{"cwd":"work"}"#);

    let error = RunCommandTool
        .execute(request, &context)
        .await
        .expect_err("the command argument is missing");

    assert_eq!(
        error,
        ToolError::invalid_arguments("run_command", "missing string field `command`")
    );
    assert!(context.recorded().is_empty());
}

#[test]
fn read_image_work_serializes_with_its_kind_tag_and_round_trips() {
    let work = HandWork::ReadImage {
        path: "assets/logo.png".to_owned(),
    };

    let json = serde_json::to_value(&work).expect("the work serializes");

    assert_eq!(json["kind"], "read_image");
    assert_eq!(json["path"], "assets/logo.png");
    let parsed: HandWork = serde_json::from_value(json).expect("the work deserializes");
    assert_eq!(parsed, work);
}

#[test]
fn hand_output_round_trips_with_and_without_an_image() {
    let image = png_bytes();
    let with_image = HandOutput::success("read 8 bytes of image/png").with_image(image.clone());

    let json = serde_json::to_value(&with_image).expect("the output serializes");

    assert!(json.get("image").is_some());
    let parsed: HandOutput = serde_json::from_value(json).expect("the output deserializes");
    assert_eq!(parsed, with_image);
    assert_eq!(parsed.image, Some(image));

    let without = HandOutput::failure("no such file");
    let json = serde_json::to_value(&without).expect("the output serializes");
    assert!(json.get("image").is_none());
    let parsed: HandOutput = serde_json::from_value(json).expect("the output deserializes");
    assert_eq!(parsed, without);
    assert!(parsed.image.is_none());
}

#[test]
fn an_old_hand_output_json_without_an_image_key_loads_with_no_image() {
    let parsed: HandOutput = serde_json::from_str(r#"{"text":"hello","failed":false}"#)
        .expect("old serialized data loads");

    assert_eq!(parsed, HandOutput::success("hello"));
    assert!(parsed.image.is_none());
}

#[test]
fn tool_call_response_round_trips_with_and_without_images() {
    let images = vec![image_ref("archive:logo", "image/png", 8)];
    let with_images = ToolCallResponse::success("here is the image").with_images(images.clone());

    let json = serde_json::to_value(&with_images).expect("the response serializes");

    assert!(json.get("images").is_some());
    let parsed: ToolCallResponse = serde_json::from_value(json).expect("the response deserializes");
    assert_eq!(parsed, with_images);
    assert_eq!(parsed.images, images);

    let without_images = ToolCallResponse::failure("no image");
    let json = serde_json::to_value(&without_images).expect("the response serializes");
    assert!(json.get("images").is_none());
    let parsed: ToolCallResponse = serde_json::from_value(json).expect("the response deserializes");
    assert_eq!(parsed, without_images);
    assert!(parsed.images.is_empty());
}

#[tokio::test]
async fn reading_an_image_stores_its_bytes_and_returns_a_reference() {
    let image = png_bytes();
    let context =
        RecordingContext::recording(HandOutput::success("read 8 bytes").with_image(image.clone()));
    let request = ToolCallRequest::new(call_id("call-1"), "read_image", r#"{"path":"logo.png"}"#);

    let response = ReadImageTool
        .execute(request, &context)
        .await
        .expect("the tool runs");

    assert_eq!(ReadImageTool.kind(), ToolKind::Hand);
    assert_eq!(response.output, "read 8 bytes");
    assert!(!response.failed);
    assert_eq!(response.images.len(), 1);
    assert_eq!(response.images[0].mime_type(), "image/png");
    assert_eq!(response.images[0].original_bytes(), image.original_bytes());
    assert_eq!(
        context.recorded(),
        vec![HandWork::ReadImage {
            path: "logo.png".to_owned(),
        }]
    );
    assert_eq!(context.stored(), vec![image]);
}

#[tokio::test]
async fn a_hand_result_without_an_image_returns_no_images_and_stores_nothing() {
    let context = RecordingContext::recording(HandOutput::success("logo.txt is not an image"));
    let request = ToolCallRequest::new(call_id("call-1"), "read_image", r#"{"path":"logo.txt"}"#);

    let response = ReadImageTool
        .execute(request, &context)
        .await
        .expect("the tool runs");

    assert_eq!(response.output, "logo.txt is not an image");
    assert!(response.images.is_empty());
    assert!(context.stored().is_empty());
}

#[tokio::test]
async fn the_default_run_in_hand_with_images_stores_an_image_result() {
    let image = png_bytes();
    let context =
        RecordingContext::recording(HandOutput::success("read 8 bytes").with_image(image.clone()));
    let ctx: &dyn ToolContext = &context;

    let response = ctx
        .run_in_hand_with_images(HandWork::ReadImage {
            path: "logo.png".to_owned(),
        })
        .await
        .expect("the work runs");

    assert_eq!(response.output, "read 8 bytes");
    assert!(!response.failed);
    assert_eq!(response.images.len(), 1);
    assert_eq!(response.images[0].mime_type(), "image/png");
    assert_eq!(response.images[0].original_bytes(), image.original_bytes());
    assert_eq!(context.stored(), vec![image]);
}

#[tokio::test]
async fn the_default_run_in_hand_with_images_stores_nothing_for_an_image_less_result() {
    let context = RecordingContext::recording(HandOutput::failure("not an image"));
    let ctx: &dyn ToolContext = &context;

    let response = ctx
        .run_in_hand_with_images(HandWork::ReadImage {
            path: "notes.md".to_owned(),
        })
        .await
        .expect("the work runs");

    assert_eq!(response.output, "not an image");
    assert!(response.failed);
    assert!(response.images.is_empty());
    assert!(context.stored().is_empty());
}

#[test]
fn an_after_tool_hook_sees_the_images_the_result_carried() {
    let seen: Arc<Mutex<Vec<Vec<ImageRef>>>> = Arc::new(Mutex::new(Vec::new()));
    let recorder = Arc::clone(&seen);
    let registry = Registry::new();
    registry.install(Arc::new(TestPlugin::named("observer").with_hook(
        Hook::after_tool(move |result| {
            recorder
                .lock()
                .expect("seen images")
                .push(result.images.clone());
            None
        }),
    )));
    let resolved = registry.resolve(&["observer".to_owned()]);
    let hooks = resolved.hooks();
    let Hook::AfterTool(handler) = &hooks[0] else {
        panic!("expected an after_tool hook");
    };

    let images = vec![image_ref("archive:logo", "image/png", 8)];
    let view = ToolResultView::new(call_id("call-1"), "read_image", "the logo", false)
        .with_images(images.clone());

    assert_eq!(handler(&view), None);
    assert_eq!(
        seen.lock().expect("seen images").as_slice(),
        [images].as_slice()
    );

    let without_images = ToolResultView::new(call_id("call-2"), "run_command", "ok", false);
    assert!(without_images.images.is_empty());
}

#[test]
fn image_bytes_reject_a_malformed_mime_type() {
    assert_eq!(
        ImageBytes::new("", vec![1]),
        Err(ImageBytesError::EmptyMimeType)
    );
    assert_eq!(
        ImageBytes::new("png", vec![1]),
        Err(ImageBytesError::InvalidMimeType("png".to_owned()))
    );
    assert_eq!(
        ImageBytes::new("image/", vec![1]),
        Err(ImageBytesError::InvalidMimeType("image/".to_owned()))
    );
    assert_eq!(
        ImageBytes::new("/png", vec![1]),
        Err(ImageBytesError::InvalidMimeType("/png".to_owned()))
    );
    assert_eq!(
        ImageBytes::new("image/png/extra", vec![1]),
        Err(ImageBytesError::InvalidMimeType(
            "image/png/extra".to_owned()
        ))
    );

    let bytes = ImageBytes::new("image/png", vec![1, 2, 3]).expect("a valid mime type is accepted");
    assert_eq!(bytes.mime_type(), "image/png");
    assert_eq!(bytes.data(), [1, 2, 3]);
    assert_eq!(bytes.original_bytes(), 3);
}
