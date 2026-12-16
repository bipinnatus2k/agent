//! What the model would actually receive for a Transcript branch.

mod common;

use agent_core::{
    AnswerValue, AttentionKind, ConversationId, EntryKind, ImageRef, ModelContext, OutputRef,
    ToolOutputPolicy,
};
use agent_model::{
    ImageContent, Limits, Message, MessageRole, ModelError, ModelRequest, NoImages, ToolDefinition,
    build_request, build_request_with_images,
};
use common::{
    Fixture, answer, attention, attention_id, call_id, external_output, image_ref, inline_output,
    tool_call,
};
use serde_json::json;

/// Returns the text of every message, for readable assertions.
fn texts(request: &ModelRequest) -> Vec<String> {
    request
        .messages()
        .iter()
        .map(|message| match message {
            Message::User { text, .. } => text.clone(),
            Message::Assistant { text, .. } => text.clone(),
            Message::Tool(result) => result.text().to_owned(),
        })
        .collect()
}

#[test]
fn user_assistant_and_tool_results_keep_order_roles_and_text() {
    let mut fixture = Fixture::new();
    fixture.user("list the files");
    let shell = tool_call("call-a", "shell", "{\n  \"cmd\": \"ls -la\"\n}");
    let read = tool_call("call-b", "read_file", "{\"path\":\"a.txt\"}");
    fixture.assistant("I will look.", vec![shell.clone(), read.clone()]);
    let shell_output = inline_output("file-a\nfile-b\n");
    fixture.tool_result(
        &shell.call_id().clone(),
        "shell",
        shell_output.clone(),
        false,
    );
    fixture.tool_result(
        &read.call_id().clone(),
        "read_file",
        inline_output("hi"),
        true,
    );

    let request = build_request(
        &fixture.context(),
        "you are a test agent",
        &[],
        Limits::default(),
    )
    .expect("request builds");

    assert_eq!(request.system(), "you are a test agent");
    let roles = request
        .messages()
        .iter()
        .map(Message::role)
        .collect::<Vec<_>>();
    assert_eq!(
        roles,
        vec![
            MessageRole::User,
            MessageRole::Assistant,
            MessageRole::Tool,
            MessageRole::Tool,
        ]
    );
    assert_eq!(request.messages()[0].text(), Some("list the files"));

    let assistant = &request.messages()[1];
    assert_eq!(assistant.text(), Some("I will look."));
    assert_eq!(
        assistant
            .tool_calls()
            .iter()
            .map(|call| call.call_id().as_str())
            .collect::<Vec<_>>(),
        vec!["call-a", "call-b"]
    );

    let first = request.messages()[2]
        .as_tool_result()
        .expect("tool message");
    assert_eq!(first.call_id(), &shell.call_id().clone());
    assert_eq!(first.tool_name(), "shell");
    assert_eq!(first.text(), shell_output.visible_text());
    assert!(!first.failed());

    let second = request.messages()[3]
        .as_tool_result()
        .expect("tool message");
    assert_eq!(second.call_id(), &read.call_id().clone());
    assert_eq!(second.tool_name(), "read_file");
    assert!(second.failed());
}

#[test]
fn checkpoint_summary_leads_and_turn_context_follows() {
    let mut fixture = Fixture::new();
    let earlier_user = fixture.user("do the thing");
    let earlier_assistant = fixture.assistant("working on it", Vec::new());
    fixture.append(EntryKind::Checkpoint {
        summary: "We agreed to do the thing.".to_owned(),
        summarized_entries: vec![earlier_user, earlier_assistant],
        kept_entries: Vec::new(),
        turn_context: Some("still editing main.rs".to_owned()),
    });
    fixture.user("continue");

    let context = fixture.context();
    assert_eq!(context.turn_context(), Some("still editing main.rs"));
    let request = build_request(&context, "system", &[], Limits::default()).expect("request");

    assert_eq!(request.messages().len(), 2);
    let summary = request.messages()[0].text().expect("summary text");
    assert_eq!(request.messages()[0].role(), MessageRole::User);
    assert!(
        summary.starts_with("[Summary of earlier work]"),
        "{summary}"
    );
    assert!(summary.contains("We agreed to do the thing."), "{summary}");
    let summary_at = summary.find("We agreed").expect("summary body");
    let turn_context_at = summary
        .find("[Current turn context]")
        .expect("turn context label");
    assert!(summary_at < turn_context_at, "{summary}");
    assert!(summary.contains("still editing main.rs"), "{summary}");
    assert_eq!(request.messages()[1].text(), Some("continue"));
}

#[test]
fn handoff_summary_is_labelled_as_a_handoff() {
    let mut fixture = Fixture::new();
    let earlier = fixture.user("write the report");
    fixture.append(EntryKind::Handoff {
        summary: "The report is written and reviewed.".to_owned(),
        summarized_entries: vec![earlier],
        kept_entries: Vec::new(),
        turn_context: None,
    });

    let request = build_request(&fixture.context(), "system", &[], Limits::default())
        .expect("request builds");
    let summary = request.messages()[0].text().expect("summary text");
    assert!(summary.contains("Summary of earlier work"), "{summary}");
    assert!(summary.contains("(handoff)"), "{summary}");
    assert!(summary.contains("The report is written"), "{summary}");
}

#[test]
fn attention_and_answer_are_readable_and_approved_differs_from_rejected() {
    let approved = {
        let mut fixture = Fixture::new();
        let id = attention_id("ask-1");
        fixture.append(attention(&id, "Run the deploy?", AttentionKind::Approval));
        fixture.append(answer(&id, AnswerValue::Approved));
        texts(
            &build_request(&fixture.context(), "system", &[], Limits::default()).expect("request"),
        )
    };
    let rejected = {
        let mut fixture = Fixture::new();
        let id = attention_id("ask-2");
        fixture.append(attention(&id, "Run the deploy?", AttentionKind::Approval));
        fixture.append(answer(&id, AnswerValue::Rejected));
        texts(
            &build_request(&fixture.context(), "system", &[], Limits::default()).expect("request"),
        )
    };
    let question = {
        let mut fixture = Fixture::new();
        let id = attention_id("ask-3");
        fixture.append(attention(&id, "Which colour?", AttentionKind::Question));
        fixture.append(answer(&id, AnswerValue::Text("blue".to_owned())));
        texts(
            &build_request(&fixture.context(), "system", &[], Limits::default()).expect("request"),
        )
    };

    assert!(
        approved[0].contains("Approval requested"),
        "{:?}",
        approved[0]
    );
    assert!(approved[0].contains("Run the deploy?"), "{:?}", approved[0]);
    assert!(approved[1].contains("approved"), "{:?}", approved[1]);
    assert!(rejected[1].contains("rejected"), "{:?}", rejected[1]);
    assert_ne!(approved[1], rejected[1]);
    assert!(
        question[0].contains("Question to the user"),
        "{:?}",
        question[0]
    );
    assert!(question[1].contains("blue"), "{:?}", question[1]);
}

#[test]
fn large_tool_output_is_sent_as_preview_and_reference() {
    let mut fixture = Fixture::new();
    fixture.user("dump the log");
    let dump = tool_call("call-dump", "shell", "{}");
    fixture.assistant("", vec![dump.clone()]);
    let full_text = "line of log output\n".repeat(6_000);
    let output = external_output(&full_text);
    assert!(
        output.is_external(),
        "the fixture must be externally stored"
    );
    fixture.tool_result(&dump.call_id().clone(), "shell", output.clone(), false);

    let request = build_request(&fixture.context(), "system", &[], Limits::default())
        .expect("request builds");
    let tool = request.messages()[2]
        .as_tool_result()
        .expect("tool message");
    assert_eq!(tool.text(), output.visible_text());
    assert!(
        tool.text().len() <= ToolOutputPolicy::default().preview_bytes(),
        "preview is {} bytes",
        tool.text().len()
    );
    assert!(tool.text().contains("bytes omitted"), "{}", tool.text());
    assert!(tool.text().contains("entry:big"), "{}", tool.text());
    assert!(
        !tool.text().contains(&full_text),
        "the full text must not be sent"
    );
    assert!(tool.text().len() < full_text.len() / 10);
}

#[test]
fn a_dangling_tool_call_is_named() {
    let mut fixture = Fixture::new();
    fixture.user("run it");
    fixture.assistant("", vec![tool_call("call-pending", "shell", "{}")]);

    let error = build_request(&fixture.context(), "system", &[], Limits::default())
        .expect_err("a call without a result must fail");
    match &error {
        ModelError::DanglingToolCall { call_id } => assert_eq!(call_id.as_str(), "call-pending"),
        other => panic!("unexpected error: {other:?}"),
    }
    assert!(error.to_string().contains("call-pending"), "{error}");
}

#[test]
fn a_tool_result_without_its_call_is_rejected() {
    let mut fixture = Fixture::new();
    fixture.user("hello");
    fixture.assistant("hi", Vec::new());
    fixture.tool_result(&call_id("call-orphan"), "shell", inline_output("x"), false);

    let error = build_request(&fixture.context(), "system", &[], Limits::default())
        .expect_err("a result without a call must fail");
    match &error {
        ModelError::OrphanToolResult { call_id } => assert_eq!(call_id.as_str(), "call-orphan"),
        other => panic!("unexpected error: {other:?}"),
    }
}

#[test]
fn tool_arguments_pass_through_byte_for_byte() {
    let arguments = "{ \"text\" :\t\"héllo 世界\" ,\n  \"n\": 1 }";
    let mut fixture = Fixture::new();
    fixture.user("echo");
    let call = tool_call("call-echo", "echo", arguments);
    fixture.assistant("", vec![call.clone()]);
    fixture.tool_result(&call.call_id().clone(), "echo", inline_output("ok"), false);

    let request = build_request(&fixture.context(), "system", &[], Limits::default())
        .expect("request builds");
    let received = &request.messages()[1].tool_calls()[0];
    assert_eq!(received.arguments(), arguments);
    assert_eq!(received.arguments().as_bytes(), arguments.as_bytes());
}

#[test]
fn system_notes_and_child_events_are_rendered_and_unknown_is_skipped() {
    let mut fixture = Fixture::new();
    fixture.append(EntryKind::SystemNote {
        text: "compaction is available".to_owned(),
    });
    let child = ConversationId::new("child-1").expect("child id");
    fixture.append(EntryKind::ChildSpawned {
        child_id: child.clone(),
        request: "read the logs".to_owned(),
    });
    fixture.append(EntryKind::ChildReported {
        child_id: child,
        report: "found three errors".to_owned(),
    });
    fixture.append(EntryKind::Unknown);

    let request = build_request(&fixture.context(), "system", &[], Limits::default())
        .expect("request builds");
    let texts = texts(&request);
    assert_eq!(texts.len(), 3, "{texts:?}");
    assert!(texts[0].contains("[System note]"), "{:?}", texts[0]);
    assert!(
        texts[0].contains("compaction is available"),
        "{:?}",
        texts[0]
    );
    assert!(texts[1].contains("child-1"), "{:?}", texts[1]);
    assert!(texts[1].contains("read the logs"), "{:?}", texts[1]);
    assert!(texts[2].contains("Report from child"), "{:?}", texts[2]);
    assert!(texts[2].contains("found three errors"), "{:?}", texts[2]);
}

#[test]
fn system_prompt_tools_and_limits_are_carried() {
    let mut fixture = Fixture::new();
    fixture.user("hello");
    let tools = vec![ToolDefinition::new(
        "shell",
        "run a command",
        json!({"type": "object", "properties": {"cmd": {"type": "string"}}}),
    )];
    let limits = Limits::new(Some(512), Some(0.25));

    let request =
        build_request(&fixture.context(), "be brief", &tools, limits).expect("request builds");
    assert_eq!(request.system(), "be brief");
    assert_eq!(request.tools(), tools.as_slice());
    assert_eq!(request.limits(), limits);
    assert_eq!(request.limits().max_output_tokens(), Some(512));
    assert_eq!(request.limits().temperature(), Some(0.25));
}

#[test]
fn images_are_carried_into_the_request() {
    // A caller may still build a request directly; images a tool returned arrive through
    // `build_request_with_images`, tested below.
    let image = ImageContent::new("image/png", vec![0x89, b'P', b'N', b'G']);
    let request = ModelRequest::new(
        "system",
        vec![Message::user_with_images(
            "look at this",
            vec![image.clone()],
        )],
        Vec::new(),
        Limits::default(),
    );

    assert_eq!(request.messages()[0].role(), MessageRole::User);
    assert_eq!(request.messages()[0].images(), &[image]);
    assert_eq!(request.messages()[0].images()[0].mime_type(), "image/png");
    assert_eq!(
        request.messages()[0].images()[0].data(),
        &[0x89, b'P', b'N', b'G']
    );
}

/// Builds a context with one user turn, one assistant tool call, and one tool result carrying
/// `images`.
fn context_with_tool_images(text: &str, images: Vec<ImageRef>) -> ModelContext {
    let mut fixture = Fixture::new();
    fixture.user("look at the image");
    let call = tool_call("call-image", "read", "{\"path\":\"a.png\"}");
    fixture.assistant("", vec![call.clone()]);
    fixture.tool_result_with_images(
        &call.call_id().clone(),
        "read",
        inline_output(text),
        images,
        false,
    );
    fixture.context()
}

#[test]
fn a_resolved_tool_image_is_attached_and_the_text_is_unchanged() {
    let bytes = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    let context = context_with_tool_images(
        "diagram.png (256x256)",
        vec![image_ref("image:one", "image/png", bytes.len())],
    );

    let request = build_request_with_images(
        &context,
        "system",
        &[],
        Limits::default(),
        &|reference: &OutputRef| (reference.as_str() == "image:one").then(|| bytes.clone()),
    )
    .expect("request builds");

    let tool = request.messages()[2]
        .as_tool_result()
        .expect("tool message");
    assert_eq!(tool.text(), "diagram.png (256x256)");
    assert_eq!(tool.images().len(), 1);
    assert_eq!(tool.images()[0].mime_type(), "image/png");
    assert_eq!(tool.images()[0].data(), bytes.as_slice());
}

#[test]
fn two_tool_images_keep_the_order_the_tool_produced() {
    let png = vec![1, 2, 3];
    let jpeg = vec![4, 5, 6, 7];
    let context = context_with_tool_images(
        "two images",
        vec![
            image_ref("image:first", "image/png", png.len()),
            image_ref("image:second", "image/jpeg", jpeg.len()),
        ],
    );

    let request = build_request_with_images(
        &context,
        "system",
        &[],
        Limits::default(),
        &|reference: &OutputRef| match reference.as_str() {
            "image:first" => Some(png.clone()),
            "image:second" => Some(jpeg.clone()),
            _ => None,
        },
    )
    .expect("request builds");

    let tool = request.messages()[2]
        .as_tool_result()
        .expect("tool message");
    assert_eq!(tool.text(), "two images");
    assert_eq!(tool.images().len(), 2);
    assert_eq!(tool.images()[0].mime_type(), "image/png");
    assert_eq!(tool.images()[0].data(), png.as_slice());
    assert_eq!(tool.images()[1].mime_type(), "image/jpeg");
    assert_eq!(tool.images()[1].data(), jpeg.as_slice());
}

#[test]
fn a_missing_tool_image_is_described_and_the_request_still_builds() {
    let context = context_with_tool_images(
        "the image could not be read",
        vec![image_ref("image:gone", "image/png", 2048)],
    );

    let request = build_request_with_images(
        &context,
        "system",
        &[],
        Limits::default(),
        &|_: &OutputRef| None::<Vec<u8>>,
    )
    .expect("a missing image must not fail the request");

    let tool = request.messages()[2]
        .as_tool_result()
        .expect("tool message");
    assert!(tool.images().is_empty());
    assert_eq!(
        tool.text(),
        "the image could not be read\n[image image/png (2048 bytes) is not available]"
    );
}

#[test]
fn send_images_false_describes_images_and_never_consults_the_resolver() {
    let context = context_with_tool_images(
        "diagram.png (256x256)",
        vec![image_ref("image:one", "image/png", 3)],
    );
    let limits = Limits::default().with_send_images(false);
    let resolver =
        |_: &OutputRef| -> Option<Vec<u8>> { panic!("the resolver must not be consulted") };

    let request = build_request_with_images(&context, "system", &[], limits, &resolver)
        .expect("request builds");

    assert!(!request.limits().send_images());
    let tool = request.messages()[2]
        .as_tool_result()
        .expect("tool message");
    assert!(tool.images().is_empty());
    assert_eq!(
        tool.text(),
        "diagram.png (256x256)\n[image image/png (3 bytes) not shown]"
    );
}

#[test]
fn a_context_without_images_builds_the_same_request_as_before() {
    let mut fixture = Fixture::new();
    fixture.user("list the files");
    let call = tool_call("call-a", "shell", "{}");
    fixture.assistant("I will look.", vec![call.clone()]);
    fixture.tool_result(
        &call.call_id().clone(),
        "shell",
        inline_output("file-a\nfile-b\n"),
        false,
    );
    let context = fixture.context();
    let limits = Limits::new(Some(128), Some(0.25));

    let before = build_request(&context, "system", &[], limits).expect("request builds");
    let after = build_request_with_images(&context, "system", &[], limits, &NoImages)
        .expect("request builds");

    assert_eq!(before, after);
}

#[test]
fn the_four_argument_build_request_describes_images_as_unavailable() {
    let context = context_with_tool_images(
        "diagram.png (256x256)",
        vec![image_ref("image:one", "image/png", 2048)],
    );

    let request =
        build_request(&context, "system", &[], Limits::default()).expect("request builds");

    let tool = request.messages()[2]
        .as_tool_result()
        .expect("tool message");
    assert!(tool.images().is_empty());
    assert_eq!(
        tool.text(),
        "diagram.png (256x256)\n[image image/png (2048 bytes) is not available]"
    );
}
