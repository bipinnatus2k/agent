//! Brain tool tests, through the public crate interface.
//!
//! A Brain tool must declare the effect the runtime performs, both through [`BrainTool`] and,
//! identically, through the model-facing [`Tool`] view. Nothing here touches a Hand.

mod support;

use agent_plugin::ToolKind;
use agent_tools::{
    AskKind, AskTool, BrainEffect, BrainReply, BrainTool, CompactTool, SendTool, SpawnTool,
    StatusTool, StopTool, WaitTool, builtin_brain_tools,
};
use support::{RecordingContext, assert_invalid_arguments, call};

/// Asserts that the model-facing view returns the same response and is a Brain tool.
async fn assert_tool_view_matches(
    tool: &dyn BrainTool,
    name: &str,
    arguments: &str,
    reply: &BrainReply,
) {
    let context = RecordingContext::empty();

    let response = tool
        .tool()
        .execute(call(name, arguments), &context)
        .await
        .expect("the Tool view runs");

    assert_eq!(response.output, reply.response.output);
    assert_eq!(response.failed, reply.response.failed);
    assert_eq!(tool.tool().kind(), ToolKind::Brain);
    assert!(
        context.work().is_empty(),
        "a Brain tool must not touch the Hand"
    );
}

#[tokio::test]
async fn spawn_declares_a_child_and_returns_at_once() {
    let arguments = r#"{"name":"helper","message":"fix the failing test","root":"work/sub"}"#;

    let reply = SpawnTool
        .execute_brain(call("spawn", arguments))
        .await
        .expect("spawn runs");

    assert_eq!(
        reply.effect,
        BrainEffect::SpawnChild {
            name: "helper".to_owned(),
            message: "fix the failing test".to_owned(),
            root: Some("work/sub".to_owned()),
        }
    );
    assert!(reply.response.output.contains("helper"));
    assert!(!reply.response.failed);

    assert_tool_view_matches(&SpawnTool, "spawn", arguments, &reply).await;
}

#[tokio::test]
async fn spawn_rejects_names_that_cannot_be_identifiers() {
    for arguments in [
        r#"{"name":"","message":"do it"}"#,
        r#"{"name":"a/b","message":"do it"}"#,
        r#"{"name":"two words","message":"do it"}"#,
    ] {
        assert_invalid_arguments(
            SpawnTool.execute_brain(call("spawn", arguments)).await,
            "spawn",
        );
    }
}

#[tokio::test]
async fn send_without_steer_queues_a_follow_up() {
    let arguments = r#"{"to":"helper","message":"do this later","steer":false}"#;

    let reply = SendTool
        .execute_brain(call("send", arguments))
        .await
        .expect("send runs");

    assert_eq!(
        reply.effect,
        BrainEffect::Send {
            to: "helper".to_owned(),
            message: "do this later".to_owned(),
            steer: false,
        }
    );
    assert!(reply.response.output.contains("after the current Run"));

    assert_tool_view_matches(&SendTool, "send", arguments, &reply).await;
}

#[tokio::test]
async fn send_with_steer_delivers_while_the_target_works() {
    let arguments = r#"{"to":"helper","message":"try the other test","steer":true}"#;

    let reply = SendTool
        .execute_brain(call("send", arguments))
        .await
        .expect("send runs");

    assert_eq!(
        reply.effect,
        BrainEffect::Send {
            to: "helper".to_owned(),
            message: "try the other test".to_owned(),
            steer: true,
        }
    );
    assert!(reply.response.output.contains("after the current batch"));
}

#[tokio::test]
async fn stop_without_a_target_stops_the_current_run() {
    let reply = StopTool
        .execute_brain(call("stop", "{}"))
        .await
        .expect("stop runs");

    assert_eq!(reply.effect, BrainEffect::Stop { target: None });
    assert!(reply.response.output.contains("current Run"));

    assert_tool_view_matches(&StopTool, "stop", "{}", &reply).await;
}

#[tokio::test]
async fn stop_with_a_target_names_that_conversation() {
    let arguments = r#"{"target":"helper"}"#;

    let reply = StopTool
        .execute_brain(call("stop", arguments))
        .await
        .expect("stop runs");

    assert_eq!(
        reply.effect,
        BrainEffect::Stop {
            target: Some("helper".to_owned()),
        }
    );
    assert!(reply.response.output.contains("helper"));
}

#[tokio::test]
async fn status_is_a_placeholder_the_runtime_replaces() {
    let reply = StatusTool
        .execute_brain(call("status", "{}"))
        .await
        .expect("status runs");

    assert_eq!(reply.effect, BrainEffect::Status { target: None });
    assert!(
        reply.response.output.contains("runtime"),
        "the tool says its text is the runtime's to replace: {}",
        reply.response.output
    );

    assert_tool_view_matches(&StatusTool, "status", "{}", &reply).await;
}

#[tokio::test]
async fn status_can_describe_another_conversation() {
    let arguments = r#"{"target":"helper"}"#;

    let reply = StatusTool
        .execute_brain(call("status", arguments))
        .await
        .expect("status runs");

    assert_eq!(
        reply.effect,
        BrainEffect::Status {
            target: Some("helper".to_owned()),
        }
    );
    assert!(reply.response.output.contains("helper"));
}

#[tokio::test]
async fn wait_needs_at_least_one_target_and_a_positive_timeout() {
    for arguments in [
        r#"{"targets":[]}"#,
        r#"{"targets":["helper"],"timeout_seconds":0}"#,
    ] {
        assert_invalid_arguments(
            WaitTool.execute_brain(call("wait", arguments)).await,
            "wait",
        );
    }
}

#[tokio::test]
async fn wait_declares_its_targets_and_timeout() {
    let arguments = r#"{"targets":["one","two"],"timeout_seconds":30}"#;

    let reply = WaitTool
        .execute_brain(call("wait", arguments))
        .await
        .expect("wait runs");

    assert_eq!(
        reply.effect,
        BrainEffect::Wait {
            targets: vec!["one".to_owned(), "two".to_owned()],
            timeout_seconds: Some(30),
        }
    );
    assert!(reply.response.output.contains("30"));

    assert_tool_view_matches(&WaitTool, "wait", arguments, &reply).await;
}

#[tokio::test]
async fn ask_carries_the_kind_of_answer_it_wants() {
    let question_arguments = r#"{"question":"which branch should I use?","kind":"question"}"#;

    let question = AskTool
        .execute_brain(call("ask", question_arguments))
        .await
        .expect("ask runs");

    assert_eq!(
        question.effect,
        BrainEffect::Ask {
            question: "which branch should I use?".to_owned(),
            kind: AskKind::Question,
        }
    );
    assert_tool_view_matches(&AskTool, "ask", question_arguments, &question).await;

    let approval = AskTool
        .execute_brain(call(
            "ask",
            r#"{"question":"push this?","kind":"approval"}"#,
        ))
        .await
        .expect("ask runs");

    assert_eq!(
        approval.effect,
        BrainEffect::Ask {
            question: "push this?".to_owned(),
            kind: AskKind::Approval,
        }
    );
    assert!(approval.response.output.contains("approve"));
}

#[tokio::test]
async fn ask_rejects_an_empty_question() {
    assert_invalid_arguments(
        AskTool
            .execute_brain(call("ask", r#"{"question":"","kind":"question"}"#))
            .await,
        "ask",
    );
}

#[tokio::test]
async fn compact_allows_empty_keep_and_reports_the_handoff() {
    let arguments = r#"{"keep":"","handoff":true}"#;

    let reply = CompactTool
        .execute_brain(call("compact", arguments))
        .await
        .expect("compact runs");

    assert_eq!(
        reply.effect,
        BrainEffect::Compact {
            keep: String::new(),
            handoff: true,
        }
    );
    assert!(reply.response.output.contains("Handoff"));

    assert_tool_view_matches(&CompactTool, "compact", arguments, &reply).await;
}

#[tokio::test]
async fn every_brain_tool_declares_its_effect_and_the_tool_view_agrees() {
    let cases = [
        (
            "spawn",
            r#"{"name":"helper","message":"do the work"}"#,
            BrainEffect::SpawnChild {
                name: "helper".to_owned(),
                message: "do the work".to_owned(),
                root: None,
            },
        ),
        (
            "send",
            r#"{"to":"helper","message":"please stop","steer":true}"#,
            BrainEffect::Send {
                to: "helper".to_owned(),
                message: "please stop".to_owned(),
                steer: true,
            },
        ),
        (
            "stop",
            r#"{"target":"helper"}"#,
            BrainEffect::Stop {
                target: Some("helper".to_owned()),
            },
        ),
        (
            "status",
            r#"{"target":"helper"}"#,
            BrainEffect::Status {
                target: Some("helper".to_owned()),
            },
        ),
        (
            "wait",
            r#"{"targets":["one","two"],"timeout_seconds":30}"#,
            BrainEffect::Wait {
                targets: vec!["one".to_owned(), "two".to_owned()],
                timeout_seconds: Some(30),
            },
        ),
        (
            "ask",
            r#"{"question":"ship it?","kind":"approval"}"#,
            BrainEffect::Ask {
                question: "ship it?".to_owned(),
                kind: AskKind::Approval,
            },
        ),
        (
            "compact",
            r#"{"keep":"the failing test name","handoff":true}"#,
            BrainEffect::Compact {
                keep: "the failing test name".to_owned(),
                handoff: true,
            },
        ),
    ];

    let tools = builtin_brain_tools();
    assert_eq!(tools.len(), cases.len());

    for tool in &tools {
        let name = tool.tool().name();
        let case = cases
            .iter()
            .find(|(case_name, _, _)| *case_name == name)
            .expect("every Brain tool has a case");
        let arguments = case.1;
        let expected = &case.2;

        let reply = tool
            .execute_brain(call(name, arguments))
            .await
            .unwrap_or_else(|error| panic!("`{name}` rejected its valid arguments: {error}"));

        assert_eq!(&reply.effect, expected, "effect of `{name}`");
        assert!(!reply.response.failed, "`{name}` failed");
        assert_tool_view_matches(tool.as_ref(), name, arguments, &reply).await;
    }
}

#[tokio::test]
async fn every_brain_tool_names_itself_when_the_arguments_are_invalid() {
    let invalid = [
        ("spawn", r#"{"message":"do it"}"#),
        ("send", r#"{"message":"later","steer":false}"#),
        ("stop", r#"{"target":7}"#),
        ("status", r#"{"target":7}"#),
        ("wait", r#"{"targets":[]}"#),
        ("ask", r#"{"question":"why?","kind":"maybe"}"#),
        ("compact", r#"{"keep":"only the last turn"}"#),
    ];

    let tools = builtin_brain_tools();
    for (name, arguments) in invalid {
        let tool = tools
            .iter()
            .find(|tool| tool.tool().name() == name)
            .unwrap_or_else(|| panic!("`{name}` is a built-in Brain tool"));

        assert_invalid_arguments(tool.execute_brain(call(name, arguments)).await, name);
    }
}

#[test]
fn a_brain_effect_is_tagged_plain_data() {
    let effect = BrainEffect::SpawnChild {
        name: "helper".to_owned(),
        message: "do it".to_owned(),
        root: None,
    };

    let json = serde_json::to_value(&effect).expect("the effect serializes");

    assert_eq!(json["kind"], "spawn_child");
    assert_eq!(json["content"]["name"], "helper");
    assert!(json["content"]["root"].is_null());
    let parsed: BrainEffect = serde_json::from_value(json).expect("the effect deserializes");
    assert_eq!(parsed, effect);
}

#[test]
fn ask_kind_uses_its_wire_names() {
    let json = serde_json::to_value(AskKind::Approval).expect("the kind serializes");

    assert_eq!(json, "approval");
    let parsed: AskKind = serde_json::from_value(json).expect("the kind deserializes");
    assert_eq!(parsed, AskKind::Approval);
}
