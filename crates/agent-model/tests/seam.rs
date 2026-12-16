//! The public test double and the progress contract.

use std::sync::Arc;

use agent_core::{ToolCall, ToolCallId};
use agent_model::{
    Limits, Message, Model, ModelError, ModelReply, ModelRequest, ProgressEvent, ProgressSink,
    ScriptedModel, Usage,
};
use async_trait::async_trait;

fn request(system: &str) -> ModelRequest {
    ModelRequest::new(
        system,
        vec![Message::user("hello")],
        Vec::new(),
        Limits::default(),
    )
}

fn tool_call(id: &str, arguments: &str) -> ToolCall {
    ToolCall::new(ToolCallId::new(id).expect("call id"), "echo", arguments)
}

#[tokio::test]
async fn scripted_model_replies_in_order_records_requests_and_returns_queued_errors() {
    let arguments = "{ \"spaced\" : \"json\" }\n";
    let model = ScriptedModel::new(vec![
        Ok(ModelReply::text("first").with_usage(Usage::new(3, 4, Some(1)))),
        Err(ModelError::Provider {
            message: "provider unavailable".to_owned(),
        }),
        Ok(ModelReply::tool_calls(vec![tool_call("call-1", arguments)])),
    ]);
    assert_eq!(model.remaining(), 3);

    let first = model
        .complete(request("one"), ProgressSink::noop())
        .await
        .expect("first reply");
    assert_eq!(first.text_content(), "first");
    assert_eq!(first.usage(), Usage::new(3, 4, Some(1)));
    assert_eq!(model.remaining(), 2);

    let second = model
        .complete(request("two"), ProgressSink::noop())
        .await
        .expect_err("queued error");
    match &second {
        ModelError::Provider { message } => assert_eq!(message, "provider unavailable"),
        other => panic!("unexpected error: {other:?}"),
    }
    assert_eq!(model.remaining(), 1);

    let third = model
        .complete(request("three"), ProgressSink::noop())
        .await
        .expect("third reply");
    assert_eq!(third.requested_tool_calls().len(), 1);
    assert_eq!(third.requested_tool_calls()[0].arguments(), arguments);
    assert_eq!(third.stop(), &agent_model::StopReason::ToolUse);
    assert_eq!(model.remaining(), 0);

    let exhausted = model
        .complete(request("four"), ProgressSink::noop())
        .await
        .expect_err("no reply left");
    assert!(matches!(exhausted, ModelError::ScriptedModelExhausted));

    let requests = model.requests();
    assert_eq!(requests.len(), 4);
    assert_eq!(requests[0].system(), "one");
    assert_eq!(requests[1].system(), "two");
    assert_eq!(requests[2].messages()[0].text(), Some("hello"));
}

#[tokio::test]
async fn a_shared_model_behaves_like_a_model() {
    let shared: Arc<dyn Model> = Arc::new(ScriptedModel::new(vec![Ok(ModelReply::text("shared"))]));
    let reply = shared
        .complete(request("system"), ProgressSink::noop())
        .await
        .expect("reply");
    assert_eq!(reply.text_content(), "shared");
}

/// A model that reports deltas before returning its complete reply.
struct ChattyModel;

#[async_trait]
impl Model for ChattyModel {
    async fn complete(
        &self,
        _request: ModelRequest,
        progress: ProgressSink,
    ) -> Result<ModelReply, ModelError> {
        progress.text_delta("Hel");
        progress.reasoning_delta("thinking");
        progress.text_delta("lo");
        Ok(ModelReply::text("Hello").with_reasoning("thinking"))
    }
}

#[test]
fn a_noop_sink_drops_deltas_without_failing() {
    let sink = ProgressSink::noop();
    assert!(!sink.is_enabled());
    assert!(!sink.text_delta("ignored"));
    assert!(!sink.reasoning_delta("ignored"));
}

#[tokio::test]
async fn a_dropped_progress_receiver_does_not_break_the_call() {
    let (sink, receiver) = ProgressSink::channel(4);
    drop(receiver);
    let reply = ChattyModel
        .complete(request("system"), sink)
        .await
        .expect("the call succeeds with no listener");
    assert_eq!(reply.text_content(), "Hello");
    assert_eq!(reply.reasoning(), Some("thinking"));
}

#[tokio::test]
async fn a_full_progress_receiver_drops_deltas_without_breaking_the_call() {
    let (sink, mut receiver) = ProgressSink::channel(1);
    let reply = ChattyModel
        .complete(request("system"), sink)
        .await
        .expect("a full channel must not fail the call");
    assert_eq!(reply.text_content(), "Hello");
    assert_eq!(
        receiver.try_recv().expect("one delta fit"),
        ProgressEvent::TextDelta("Hel".to_owned())
    );
    assert!(receiver.try_recv().is_err(), "later deltas were dropped");
}
