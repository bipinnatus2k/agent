//! Pure `genai` conversions and stream assembly, without any network access.

mod common;

use agent_core::{OutputRef, ToolCall, ToolCallId};
use agent_model::genai::{
    GenaiConfig, GenaiModel, StreamAccumulator, check_api_key, from_genai_response,
    to_genai_options, to_genai_request, to_genai_tools,
};
use agent_model::{
    ImageContent, Limits, Message, ModelError, ModelRequest, ProgressEvent, ProgressSink,
    StopReason, ToolDefinition, ToolResultMessage, Usage, build_request_with_images,
};
use common::{Fixture, image_ref, inline_output, tool_call};
use genai::ModelIden;
use genai::adapter::AdapterKind;
use genai::chat::{
    BinarySource, ChatResponse, ChatRole, ChatStreamEvent,
    ChatStreamEvent::{Chunk, End, Start, ToolCallChunk},
    ContentPart, MessageContent, PromptTokensDetails, StopReason as GenaiStopReason, StreamChunk,
    StreamEnd, ToolCall as GenaiToolCall, ToolChunk, Usage as GenaiUsage,
};
use serde_json::{Value, json};

/// Builds the provider model identity used by test responses.
fn model_iden() -> ModelIden {
    ModelIden::new(AdapterKind::OpenAI, "gpt-test")
}

/// Builds a provider usage report with a cached-input count.
fn genai_usage() -> GenaiUsage {
    GenaiUsage {
        prompt_tokens: Some(11),
        prompt_tokens_details: Some(PromptTokensDetails {
            cached_tokens: Some(5),
            ..PromptTokensDetails::default()
        }),
        completion_tokens: Some(7),
        completion_tokens_details: None,
        total_tokens: Some(18),
    }
}

/// Builds a complete provider response around the given content and stop reason.
fn response(
    content: MessageContent,
    stop: Option<GenaiStopReason>,
    usage: GenaiUsage,
) -> ChatResponse {
    ChatResponse {
        content,
        reasoning_content: None,
        model_iden: model_iden(),
        provider_model_iden: model_iden(),
        stop_reason: stop,
        usage,
        captured_raw_body: None,
        response_id: None,
    }
}

/// Builds a provider tool call.
fn genai_call(id: &str, name: &str, arguments: Value) -> GenaiToolCall {
    GenaiToolCall {
        call_id: id.to_owned(),
        fn_name: name.to_owned(),
        fn_arguments: arguments,
        thought_signatures: None,
    }
}

#[test]
fn request_conversion_keeps_system_roles_tool_calls_and_tool_results() {
    let call = ToolCall::new(
        ToolCallId::new("call-a").expect("call id"),
        "shell",
        "{ \"cmd\": \"ls\" }",
    );
    let request = ModelRequest::new(
        "system prompt",
        vec![
            Message::user("list the files"),
            Message::assistant_with_tool_calls("I will look.", vec![call.clone()]),
            Message::tool_result(ToolResultMessage::new(
                call.call_id().clone(),
                "shell",
                "file-a\nfile-b",
                false,
            )),
        ],
        vec![ToolDefinition::new(
            "shell",
            "run a command",
            json!({"type": "object", "properties": {"cmd": {"type": "string"}}}),
        )],
        Limits::default(),
    );

    let chat = to_genai_request(&request);

    assert_eq!(chat.system.as_deref(), Some("system prompt"));
    assert_eq!(chat.messages.len(), 3);
    assert_eq!(chat.messages[0].role, ChatRole::User);
    assert_eq!(
        chat.messages[0].content.first_text(),
        Some("list the files")
    );
    assert_eq!(chat.messages[1].role, ChatRole::Assistant);
    assert_eq!(chat.messages[1].content.first_text(), Some("I will look."));
    let calls = chat.messages[1].content.tool_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].call_id, "call-a");
    assert_eq!(calls[0].fn_name, "shell");
    assert_eq!(calls[0].fn_arguments, json!({"cmd": "ls"}));
    assert_eq!(chat.messages[2].role, ChatRole::Tool);
    let responses = chat.messages[2].content.tool_responses();
    assert_eq!(responses.len(), 1);
    assert_eq!(responses[0].call_id, "call-a");
    assert_eq!(responses[0].fn_name.as_deref(), Some("shell"));
    assert_eq!(responses[0].content, "file-a\nfile-b");

    let tools = chat.tools.expect("tools are set");
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].name.as_str(), "shell");
    assert_eq!(tools[0].description.as_deref(), Some("run a command"));
    assert_eq!(
        tools[0].schema,
        Some(json!({"type": "object", "properties": {"cmd": {"type": "string"}}}))
    );
}

#[test]
fn tool_definitions_convert_to_provider_tools() {
    let tools = to_genai_tools(&[
        ToolDefinition::new(
            "shell",
            "run a command",
            json!({"type": "object", "properties": {"cmd": {"type": "string"}}}),
        ),
        ToolDefinition::new("read_file", "read a file", json!({"type": "object"})),
    ]);
    assert_eq!(tools.len(), 2);
    assert_eq!(tools[0].name.as_str(), "shell");
    assert_eq!(tools[0].description.as_deref(), Some("run a command"));
    assert_eq!(tools[1].name.as_str(), "read_file");
    assert_eq!(
        tools[1].schema,
        Some(json!({"type": "object"})),
        "the JSON Schema is passed through unchanged"
    );
    assert!(to_genai_tools(&[]).is_empty());
}

#[test]
fn user_images_become_binary_content_parts() {
    let request = ModelRequest::new(
        "system",
        vec![Message::user_with_images(
            "look at this",
            vec![ImageContent::new("image/png", vec![1, 2, 3])],
        )],
        Vec::new(),
        Limits::default(),
    );

    let chat = to_genai_request(&request);
    let parts = chat.messages[0].content.parts();
    assert_eq!(parts.len(), 2, "{parts:?}");
    assert_eq!(parts[0].as_text(), Some("look at this"));
    let binary = parts[1].as_binary().expect("binary part");
    assert_eq!(binary.content_type, "image/png");
    match &binary.source {
        BinarySource::Base64(data) => assert_eq!(data.as_ref(), "AQID"),
        other => panic!("unexpected binary source: {other:?}"),
    }
}

#[test]
fn tool_images_become_a_following_user_message_with_binary_parts() {
    let png = vec![1, 2, 3];
    let jpeg = vec![4, 5, 6, 7];
    let mut fixture = Fixture::new();
    fixture.user("read the image");
    let call = tool_call("call-read", "read", "{\"path\":\"a.png\"}");
    fixture.assistant("", vec![call.clone()]);
    fixture.tool_result_with_images(
        &call.call_id().clone(),
        "read",
        inline_output("diagram.png (256x256)"),
        vec![
            image_ref("image:first", "image/png", png.len()),
            image_ref("image:second", "image/jpeg", jpeg.len()),
        ],
        false,
    );
    let request = build_request_with_images(
        &fixture.context(),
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

    let chat = to_genai_request(&request);
    assert_eq!(chat.messages.len(), 4, "{:?}", chat.messages);
    assert_eq!(chat.messages[2].role, ChatRole::Tool);
    let responses = chat.messages[2].content.tool_responses();
    assert_eq!(responses.len(), 1);
    assert_eq!(responses[0].content, "diagram.png (256x256)");
    assert!(
        chat.messages[2]
            .content
            .parts()
            .iter()
            .all(|part| part.as_binary().is_none()),
        "a tool-role message must not carry binary parts"
    );

    assert_eq!(chat.messages[3].role, ChatRole::User);
    let parts = chat.messages[3].content.parts();
    assert_eq!(parts.len(), 3, "{parts:?}");
    assert!(
        parts[0].as_text().expect("image label").contains("read"),
        "{parts:?}"
    );
    let first = parts[1].as_binary().expect("first binary part");
    assert_eq!(first.content_type, "image/png");
    match &first.source {
        BinarySource::Base64(data) => assert_eq!(data.as_ref(), "AQID"),
        other => panic!("unexpected binary source: {other:?}"),
    }
    let second = parts[2].as_binary().expect("second binary part");
    assert_eq!(second.content_type, "image/jpeg");
    match &second.source {
        BinarySource::Base64(data) => assert_eq!(data.as_ref(), "BAUGBw=="),
        other => panic!("unexpected binary source: {other:?}"),
    }
}

#[test]
fn send_images_false_produces_no_binary_parts() {
    let mut fixture = Fixture::new();
    fixture.user("read the image");
    let call = tool_call("call-read", "read", "{}");
    fixture.assistant("", vec![call.clone()]);
    fixture.tool_result_with_images(
        &call.call_id().clone(),
        "read",
        inline_output("diagram.png"),
        vec![image_ref("image:one", "image/png", 3)],
        false,
    );
    let request = build_request_with_images(
        &fixture.context(),
        "system",
        &[],
        Limits::default().with_send_images(false),
        &|_: &OutputRef| Some(vec![1, 2, 3]),
    )
    .expect("request builds");

    let chat = to_genai_request(&request);
    assert_eq!(
        chat.messages.len(),
        3,
        "no follow-up user message is added: {:?}",
        chat.messages
    );
    assert!(
        chat.messages.iter().all(|message| {
            message
                .content
                .parts()
                .iter()
                .all(|part| part.as_binary().is_none())
        }),
        "no binary part may be produced: {:?}",
        chat.messages
    );
    let responses = chat.messages[2].content.tool_responses();
    assert_eq!(responses.len(), 1);
    assert!(
        responses[0].content.contains("not shown"),
        "{}",
        responses[0].content
    );
}

#[test]
fn limits_map_to_provider_options() {
    let options = to_genai_options(Limits::new(Some(256), Some(0.5)));
    assert_eq!(options.max_tokens, Some(256));
    assert_eq!(options.temperature, Some(0.5));

    let empty = to_genai_options(Limits::default());
    assert_eq!(empty.max_tokens, None);
    assert_eq!(empty.temperature, None);
}

#[test]
fn a_text_response_maps_to_an_end_turn() {
    let reply = from_genai_response(response(
        MessageContent::from_text("hello"),
        Some(GenaiStopReason::Completed("stop".to_owned())),
        genai_usage(),
    ));

    assert_eq!(reply.text_content(), "hello");
    assert_eq!(reply.reasoning(), None);
    assert!(reply.requested_tool_calls().is_empty());
    assert_eq!(reply.stop(), &StopReason::EndTurn);
    assert_eq!(reply.usage(), Usage::new(11, 7, Some(5)));
}

#[test]
fn a_tool_call_response_maps_to_tool_use_and_keeps_the_argument_string() {
    let raw = "{ \"spaced\" :\t\"json\",\n \"n\": 1 }";
    let reply = from_genai_response(response(
        MessageContent::from_tool_calls(vec![genai_call(
            "call-1",
            "shell",
            Value::String(raw.to_owned()),
        )]),
        Some(GenaiStopReason::ToolCall("tool_calls".to_owned())),
        genai_usage(),
    ));

    assert_eq!(reply.stop(), &StopReason::ToolUse);
    assert_eq!(reply.requested_tool_calls().len(), 1);
    assert_eq!(reply.requested_tool_calls()[0].call_id().as_str(), "call-1");
    assert_eq!(reply.requested_tool_calls()[0].name(), "shell");
    assert_eq!(reply.requested_tool_calls()[0].arguments(), raw);
    assert_eq!(
        reply.requested_tool_calls()[0].arguments().as_bytes(),
        raw.as_bytes()
    );
}

#[test]
fn parsed_tool_arguments_are_re_serialized_compactly() {
    let reply = from_genai_response(response(
        MessageContent::from_tool_calls(vec![genai_call(
            "call-2",
            "read_file",
            json!({"path": "a.txt"}),
        )]),
        Some(GenaiStopReason::ToolCall("tool_use".to_owned())),
        GenaiUsage::default(),
    ));

    assert_eq!(
        reply.requested_tool_calls()[0].arguments(),
        "{\"path\":\"a.txt\"}"
    );
    assert_eq!(reply.usage(), Usage::zero());
}

#[test]
fn a_length_stop_maps_to_max_tokens_and_unknown_stops_are_preserved() {
    let max_tokens = from_genai_response(response(
        MessageContent::from_text("truncated"),
        Some(GenaiStopReason::MaxTokens("length".to_owned())),
        GenaiUsage::default(),
    ));
    assert_eq!(max_tokens.stop(), &StopReason::MaxTokens);

    let unknown = from_genai_response(response(
        MessageContent::from_text("hmm"),
        Some(GenaiStopReason::Other("failed".to_owned())),
        GenaiUsage::default(),
    ));
    assert_eq!(unknown.stop(), &StopReason::Other("failed".to_owned()));

    let filtered = from_genai_response(response(
        MessageContent::from_text("blocked"),
        Some(GenaiStopReason::ContentFilter("refusal".to_owned())),
        GenaiUsage::default(),
    ));
    assert_eq!(filtered.stop(), &StopReason::Other("refusal".to_owned()));

    let missing = from_genai_response(response(
        MessageContent::from_text("no stop reason"),
        None,
        GenaiUsage::default(),
    ));
    assert_eq!(missing.stop(), &StopReason::EndTurn);
}

#[test]
fn reasoning_content_is_carried_into_the_reply() {
    let mut response = response(
        MessageContent::from_text("answer"),
        Some(GenaiStopReason::Completed("stop".to_owned())),
        genai_usage(),
    );
    response.reasoning_content = Some("because it is".to_owned());

    let reply = from_genai_response(response);
    assert_eq!(reply.reasoning(), Some("because it is"));
    assert_eq!(reply.text_content(), "answer");
}

#[test]
fn an_unset_api_key_variable_is_named_in_the_error() {
    const ABSENT: &str = "AGENT_MODEL_TEST_ABSENT_API_KEY_VARIABLE";
    let error = GenaiModel::new(GenaiConfig::new("gpt-4o", ABSENT))
        .expect_err("an unset key variable must fail construction");
    match &error {
        ModelError::MissingApiKey { name } => assert_eq!(name, ABSENT),
        other => panic!("unexpected error: {other:?}"),
    }
    assert!(error.to_string().contains(ABSENT), "{error}");
}

#[test]
fn an_empty_api_key_is_named_in_the_error() {
    const EMPTY: &str = "AGENT_MODEL_TEST_EMPTY_API_KEY_VARIABLE";
    let error = check_api_key(EMPTY, "   ").expect_err("a blank key must fail validation");
    match &error {
        ModelError::EmptyApiKey { name } => assert_eq!(name, EMPTY),
        other => panic!("unexpected error: {other:?}"),
    }
    assert!(error.to_string().contains(EMPTY), "{error}");
    assert!(check_api_key(EMPTY, "a-key").is_ok());
}

#[test]
fn invalid_configuration_is_rejected_before_any_provider_call() {
    let empty_model = GenaiModel::new(GenaiConfig::new("", "SOME_KEY")).expect_err("empty model");
    assert!(matches!(empty_model, ModelError::InvalidConfig { .. }));
    let empty_env = GenaiModel::new(GenaiConfig::new("gpt-4o", ""))
        .expect_err("an unnamed key variable cannot be checked");
    assert!(matches!(empty_env, ModelError::InvalidConfig { .. }));
}

#[test]
fn base_url_is_kept_in_the_configuration() {
    let config =
        GenaiConfig::new("gpt-4o", "OPENAI_API_KEY").with_base_url("http://127.0.0.1:9/v1/");
    assert_eq!(config.model_name(), "gpt-4o");
    assert_eq!(config.api_key_env(), "OPENAI_API_KEY");
    assert_eq!(config.base_url(), Some("http://127.0.0.1:9/v1/"));
}

#[test]
fn streamed_deltas_are_assembled_and_forwarded() {
    let (sink, mut receiver) = ProgressSink::channel(8);
    let mut accumulator = StreamAccumulator::new();
    accumulator.push(Start, &sink);
    accumulator.push(
        Chunk(StreamChunk {
            content: "Hel".to_owned(),
        }),
        &sink,
    );
    accumulator.push(
        ChatStreamEvent::ReasoningChunk(StreamChunk {
            content: "think".to_owned(),
        }),
        &sink,
    );
    accumulator.push(
        Chunk(StreamChunk {
            content: "lo".to_owned(),
        }),
        &sink,
    );

    let reply = accumulator.finish();
    assert_eq!(reply.text_content(), "Hello");
    assert_eq!(reply.reasoning(), Some("think"));
    assert_eq!(reply.stop(), &StopReason::EndTurn);
    assert_eq!(
        receiver.try_recv().expect("text delta"),
        ProgressEvent::TextDelta("Hel".to_owned())
    );
    assert_eq!(
        receiver.try_recv().expect("reasoning delta"),
        ProgressEvent::ReasoningDelta("think".to_owned())
    );
    assert_eq!(
        receiver.try_recv().expect("text delta"),
        ProgressEvent::TextDelta("lo".to_owned())
    );
}

#[test]
fn streamed_tool_call_chunks_are_merged_into_complete_calls() {
    let sink = ProgressSink::noop();
    let mut accumulator = StreamAccumulator::new();
    for arguments in ["", "{ \"cmd\"", "{ \"cmd\": \"ls\" }"] {
        accumulator.push(
            ToolCallChunk(ToolChunk {
                tool_call: genai_call("call-1", "shell", Value::String(arguments.to_owned())),
            }),
            &sink,
        );
    }

    let reply = accumulator.finish();
    assert_eq!(reply.requested_tool_calls().len(), 1);
    assert_eq!(reply.requested_tool_calls()[0].call_id().as_str(), "call-1");
    assert_eq!(reply.requested_tool_calls()[0].name(), "shell");
    assert_eq!(
        reply.requested_tool_calls()[0].arguments(),
        "{ \"cmd\": \"ls\" }"
    );
    assert_eq!(reply.stop(), &StopReason::ToolUse);
}

#[test]
fn terminal_captured_content_wins_over_assembled_deltas() {
    let sink = ProgressSink::noop();
    let mut accumulator = StreamAccumulator::new();
    accumulator.push(
        Chunk(StreamChunk {
            content: "partial".to_owned(),
        }),
        &sink,
    );
    accumulator.push(
        End(StreamEnd {
            captured_usage: Some(genai_usage()),
            captured_stop_reason: Some(GenaiStopReason::MaxTokens("length".to_owned())),
            captured_content: Some(MessageContent::from_text("complete answer")),
            captured_reasoning_content: Some("because".to_owned()),
            captured_response_id: None,
        }),
        &sink,
    );

    let reply = accumulator.finish();
    assert_eq!(reply.text_content(), "complete answer");
    assert_eq!(reply.reasoning(), Some("because"));
    assert_eq!(reply.stop(), &StopReason::MaxTokens);
    assert_eq!(reply.usage(), Usage::new(11, 7, Some(5)));
}

#[test]
fn captured_tool_calls_come_from_the_terminal_event() {
    let sink = ProgressSink::noop();
    let mut accumulator = StreamAccumulator::new();
    accumulator.push(
        End(StreamEnd {
            captured_usage: Some(genai_usage()),
            captured_stop_reason: Some(GenaiStopReason::ToolCall("tool_calls".to_owned())),
            captured_content: Some(MessageContent::from_parts(vec![
                ContentPart::Text("calling a tool".to_owned()),
                ContentPart::ToolCall(genai_call("call-9", "shell", json!({"cmd": "ls"}))),
            ])),
            captured_reasoning_content: None,
            captured_response_id: None,
        }),
        &sink,
    );

    let reply = accumulator.finish();
    assert_eq!(reply.text_content(), "calling a tool");
    assert_eq!(reply.requested_tool_calls().len(), 1);
    assert_eq!(
        reply.requested_tool_calls()[0].arguments(),
        "{\"cmd\":\"ls\"}"
    );
    assert_eq!(reply.stop(), &StopReason::ToolUse);
}

#[test]
fn a_full_progress_receiver_does_not_disturb_assembly() {
    let (sink, receiver) = ProgressSink::channel(1);
    let mut accumulator = StreamAccumulator::new();
    for chunk in ["a", "b", "c"] {
        accumulator.push(
            Chunk(StreamChunk {
                content: chunk.to_owned(),
            }),
            &sink,
        );
    }
    drop(receiver);

    let reply = accumulator.finish();
    assert_eq!(reply.text_content(), "abc");
}
