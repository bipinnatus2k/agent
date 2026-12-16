//! Hand tool tests, through the public crate interface.
//!
//! Every test scripts what the Hand returns and then asserts what the model would observe: the
//! work the tool delegated and the response it produced.

mod support;

use agent_plugin::{HandOutput, HandWork, Tool, ToolKind};
use agent_tools::{EditTool, ReadTool, ShellTool, WriteTool};
use support::{RecordingContext, assert_invalid_arguments, call, png_bytes};

#[tokio::test]
async fn shell_runs_the_command_it_was_given() {
    let context = RecordingContext::with_output(HandOutput::success("hello\n"));

    let response = ShellTool
        .execute(
            call(
                "shell",
                r#"{"command":"echo hello","cwd":"work","timeout_seconds":30}"#,
            ),
            &context,
        )
        .await
        .expect("the shell tool runs");

    assert_eq!(ShellTool.kind(), ToolKind::Hand);
    assert_eq!(response.output, "hello\n");
    assert!(!response.failed);
    assert!(response.images.is_empty());
    assert_eq!(
        context.work(),
        vec![HandWork::Exec {
            command: "echo hello".to_owned(),
            cwd: Some("work".to_owned()),
            timeout_seconds: Some(30),
        }]
    );
}

#[tokio::test]
async fn shell_leaves_out_absent_optional_arguments() {
    let context = RecordingContext::with_output(HandOutput::success(""));

    ShellTool
        .execute(call("shell", r#"{"command":"ls"}"#), &context)
        .await
        .expect("the shell tool runs");

    assert_eq!(
        context.work(),
        vec![HandWork::Exec {
            command: "ls".to_owned(),
            cwd: None,
            timeout_seconds: None,
        }]
    );
}

#[tokio::test]
async fn shell_rejects_an_empty_command() {
    let context = RecordingContext::empty();

    assert_invalid_arguments(
        ShellTool
            .execute(call("shell", r#"{"command":""}"#), &context)
            .await,
        "shell",
    );
    assert!(context.work().is_empty(), "nothing reaches the Hand");
}

#[tokio::test]
async fn shell_rejects_a_zero_timeout() {
    let context = RecordingContext::empty();

    assert_invalid_arguments(
        ShellTool
            .execute(
                call("shell", r#"{"command":"ls","timeout_seconds":0}"#),
                &context,
            )
            .await,
        "shell",
    );
    assert!(context.work().is_empty());
}

#[tokio::test]
async fn a_failed_hand_outcome_is_a_failed_result_with_the_hand_text() {
    let context = RecordingContext::with_output(HandOutput::failure("exit code 1"));

    let response = ShellTool
        .execute(call("shell", r#"{"command":"false"}"#), &context)
        .await
        .expect("a failed Hand outcome is still a tool result");

    assert!(response.failed);
    assert_eq!(response.output, "exit code 1");
}

#[tokio::test]
async fn read_returns_a_text_file() {
    let context = RecordingContext::with_output(HandOutput::success("one\ntwo\n"));

    let response = ReadTool
        .execute(call("read", r#"{"path":"notes.txt"}"#), &context)
        .await
        .expect("the read tool runs");

    assert_eq!(ReadTool.kind(), ToolKind::Hand);
    assert_eq!(
        context.work(),
        vec![HandWork::ReadFile {
            path: "notes.txt".to_owned(),
        }]
    );
    assert_eq!(response.output, "one\ntwo\n");
    assert!(!response.failed);
    assert!(response.images.is_empty());
}

#[tokio::test]
async fn read_returns_an_image_for_an_image_extension() {
    let context = RecordingContext::with_output(
        HandOutput::success("a small image").with_image(png_bytes(8)),
    );

    let response = ReadTool
        .execute(call("read", r#"{"path":"assets/image.PNG"}"#), &context)
        .await
        .expect("reading an image runs");

    assert_eq!(
        context.work(),
        vec![HandWork::ReadImage {
            path: "assets/image.PNG".to_owned(),
        }]
    );
    assert!(!response.failed);
    assert_eq!(response.images.len(), 1);
    assert_eq!(response.images[0].mime_type(), "image/png");
    assert!(
        response.output.contains("image/png"),
        "the text names the MIME type: {}",
        response.output
    );
    assert!(
        response.output.contains("assets/image.PNG"),
        "the text names the path: {}",
        response.output
    );
    assert_eq!(context.stored().len(), 1);
    assert_eq!(context.stored()[0].data(), &[0x89; 8]);
}

#[tokio::test]
async fn read_treats_every_image_extension_as_an_image() {
    for path in [
        "clip.png",
        "clip.jpg",
        "clip.jpeg",
        "clip.gif",
        "clip.webp",
        "clip.bmp",
        "clip.JpEg",
    ] {
        let context =
            RecordingContext::with_output(HandOutput::success("an image").with_image(png_bytes(4)));
        let arguments = serde_json::json!({ "path": path }).to_string();

        ReadTool
            .execute(call("read", &arguments), &context)
            .await
            .expect("the read tool runs");

        assert_eq!(
            context.work(),
            vec![HandWork::ReadImage {
                path: path.to_owned(),
            }],
            "path {path}"
        );
    }

    for path in ["notes.txt", "Makefile", "archive.tar.gz", ".png"] {
        let context = RecordingContext::with_output(HandOutput::success("text"));
        let arguments = serde_json::json!({ "path": path }).to_string();

        ReadTool
            .execute(call("read", &arguments), &context)
            .await
            .expect("the read tool runs");

        assert_eq!(
            context.work(),
            vec![HandWork::ReadFile {
                path: path.to_owned(),
            }],
            "path {path}"
        );
    }
}

#[tokio::test]
async fn read_rejects_a_line_range_on_an_image() {
    let context = RecordingContext::with_output(HandOutput::success("unused"));

    assert_invalid_arguments(
        ReadTool
            .execute(
                call(
                    "read",
                    r#"{"path":"photo.jpg","start_line":1,"end_line":2}"#,
                ),
                &context,
            )
            .await,
        "read",
    );
    assert!(context.work().is_empty());
}

#[tokio::test]
async fn read_selects_exactly_the_requested_lines() {
    let context = RecordingContext::with_output(HandOutput::success("alpha\nbeta\ngamma\ndelta\n"));

    let response = ReadTool
        .execute(
            call(
                "read",
                r#"{"path":"notes.txt","start_line":2,"end_line":3}"#,
            ),
            &context,
        )
        .await
        .expect("a ranged read runs");

    assert_eq!(
        context.work(),
        vec![HandWork::ReadFile {
            path: "notes.txt".to_owned(),
        }],
        "the whole file is read through the Hand"
    );
    assert_eq!(response.output, "beta\ngamma\n");
    assert!(!response.failed);
}

#[tokio::test]
async fn read_with_only_a_start_line_reads_to_the_end() {
    let context = RecordingContext::with_output(HandOutput::success("alpha\nbeta\ngamma\n"));

    let response = ReadTool
        .execute(
            call("read", r#"{"path":"notes.txt","start_line":2}"#),
            &context,
        )
        .await
        .expect("a ranged read runs");

    assert_eq!(response.output, "beta\ngamma\n");
    assert!(!response.failed);
}

#[tokio::test]
async fn read_with_the_same_start_and_end_returns_one_line() {
    let context = RecordingContext::with_output(HandOutput::success("alpha\nbeta\ngamma\n"));

    let response = ReadTool
        .execute(
            call(
                "read",
                r#"{"path":"notes.txt","start_line":2,"end_line":2}"#,
            ),
            &context,
        )
        .await
        .expect("a ranged read runs");

    assert_eq!(response.output, "beta\n");
    assert!(!response.failed);
}

#[tokio::test]
async fn read_clamps_an_end_past_the_last_line() {
    let context = RecordingContext::with_output(HandOutput::success("alpha\nbeta\ngamma\ndelta\n"));

    let response = ReadTool
        .execute(
            call(
                "read",
                r#"{"path":"notes.txt","start_line":3,"end_line":99}"#,
            ),
            &context,
        )
        .await
        .expect("a ranged read runs");

    assert_eq!(response.output, "gamma\ndelta\n");
    assert!(!response.failed);
}

#[tokio::test]
async fn read_past_the_end_is_a_failed_result_not_an_error() {
    let context = RecordingContext::with_output(HandOutput::success("alpha\nbeta\ngamma\ndelta\n"));

    let response = ReadTool
        .execute(
            call(
                "read",
                r#"{"path":"notes.txt","start_line":10,"end_line":12}"#,
            ),
            &context,
        )
        .await
        .expect("the file was read, so this is a result");

    assert!(response.failed);
    assert_eq!(
        response.output,
        "`notes.txt` has 4 lines, so `start_line` 10 is past the end"
    );
    assert_eq!(
        context.work(),
        vec![HandWork::ReadFile {
            path: "notes.txt".to_owned(),
        }]
    );
}

#[tokio::test]
async fn read_rejects_an_invalid_line_range() {
    for arguments in [
        r#"{"path":"notes.txt","start_line":0}"#,
        r#"{"path":"notes.txt","end_line":2}"#,
        r#"{"path":"notes.txt","start_line":5,"end_line":4}"#,
    ] {
        let context = RecordingContext::empty();

        assert_invalid_arguments(
            ReadTool.execute(call("read", arguments), &context).await,
            "read",
        );
        assert!(context.work().is_empty(), "arguments {arguments}");
    }
}

#[tokio::test]
async fn a_failed_read_keeps_the_hand_text_even_with_a_range() {
    let context = RecordingContext::with_output(HandOutput::failure("no such file"));

    let response = ReadTool
        .execute(
            call("read", r#"{"path":"missing.txt","start_line":2}"#),
            &context,
        )
        .await
        .expect("a failed Hand outcome is still a tool result");

    assert!(response.failed);
    assert_eq!(response.output, "no such file");
}

#[tokio::test]
async fn write_sends_the_exact_content() {
    let context = RecordingContext::with_output(HandOutput::success("wrote 9 bytes"));
    let content = "line one\nline two\n";
    let arguments = serde_json::json!({ "path": "notes.txt", "content": content }).to_string();

    let response = WriteTool
        .execute(call("write", &arguments), &context)
        .await
        .expect("the write tool runs");

    assert_eq!(WriteTool.kind(), ToolKind::Hand);
    assert_eq!(
        context.work(),
        vec![HandWork::WriteFile {
            path: "notes.txt".to_owned(),
            content: content.to_owned(),
        }]
    );
    assert_eq!(response.output, "wrote 9 bytes");
    assert!(!response.failed);
}

#[tokio::test]
async fn edit_sends_an_exact_replacement() {
    let context = RecordingContext::with_output(HandOutput::success("replaced 1 occurrence"));

    let response = EditTool
        .execute(
            call("edit", r#"{"path":"lib.rs","old":"before","new":"after"}"#),
            &context,
        )
        .await
        .expect("the edit tool runs");

    assert_eq!(EditTool.kind(), ToolKind::Hand);
    assert_eq!(
        context.work(),
        vec![HandWork::EditFile {
            path: "lib.rs".to_owned(),
            old: "before".to_owned(),
            new: "after".to_owned(),
        }]
    );
    assert_eq!(response.output, "replaced 1 occurrence");
    assert!(!response.failed);
}

#[tokio::test]
async fn edit_rejects_an_empty_old_or_an_unchanged_edit() {
    for arguments in [
        r#"{"path":"lib.rs","old":"","new":"after"}"#,
        r#"{"path":"lib.rs","old":"same","new":"same"}"#,
    ] {
        let context = RecordingContext::empty();

        assert_invalid_arguments(
            EditTool.execute(call("edit", arguments), &context).await,
            "edit",
        );
        assert!(context.work().is_empty(), "arguments {arguments}");
    }
}

#[tokio::test]
async fn malformed_arguments_name_the_tool() {
    let context = RecordingContext::empty();

    assert_invalid_arguments(
        ShellTool.execute(call("shell", "not json"), &context).await,
        "shell",
    );
    assert!(context.work().is_empty());
}
