//! Serialization of the request and response types, which will cross a process boundary later.

use std::time::Duration;

use agent_hand::{
    CapturedOutput, EditFileRequest, EntryKind, ExecOutput, ExecProgram, ExecRequest, ExecStatus,
    LineRange, ReadFileRequest, Shell, WriteFileRequest,
};

#[test]
fn exec_requests_round_trip_through_json() {
    let request = ExecRequest::shell_line("ls -l")
        .cwd("sub/dir")
        .env("KEY", "value")
        .stdin_text("input\n")
        .timeout(Duration::from_millis(1500))
        .output_cap(4096);

    let json = serde_json::to_string(&request).expect("serialize");
    let back: ExecRequest = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(back, request);
    // Durations cross the boundary as whole milliseconds.
    assert!(json.contains("1500"), "{json}");
}

#[test]
fn argv_requests_round_trip_through_json() {
    let request = ExecRequest::argv("git", ["log", "--oneline"])
        .env("GIT_PAGER", "cat")
        .stdin(vec![1u8, 2, 3]);
    let json = serde_json::to_string(&request).expect("serialize");
    let back: ExecRequest = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(back, request);
    assert!(matches!(back.program, ExecProgram::Argv { .. }));
}

#[test]
fn exec_output_round_trips_through_json() {
    let output = ExecOutput {
        status: ExecStatus::TimedOut,
        exit_code: None,
        stdout: CapturedOutput {
            text: "partial".to_owned(),
            total_bytes: 9000,
            truncated: true,
            truncated_at_bytes: Some(1000),
        },
        stderr: CapturedOutput::whole("oops"),
        elapsed_ms: 250,
    };
    let json = serde_json::to_string(&output).expect("serialize");
    let back: ExecOutput = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(back, output);
}

#[test]
fn file_requests_round_trip_through_json() {
    let read = ReadFileRequest {
        path: "a/b.txt".into(),
        lines: Some(LineRange::new(2, 5)),
    };
    let json = serde_json::to_string(&read).expect("serialize");
    assert_eq!(
        serde_json::from_str::<ReadFileRequest>(&json).expect("deserialize"),
        read
    );

    let write = WriteFileRequest {
        path: "a/b.txt".into(),
        contents: "hello".to_owned(),
        create_parents: true,
    };
    let json = serde_json::to_string(&write).expect("serialize");
    assert_eq!(
        serde_json::from_str::<WriteFileRequest>(&json).expect("deserialize"),
        write
    );

    let edit = EditFileRequest {
        path: "a/b.txt".into(),
        old: "x".to_owned(),
        new: "y".to_owned(),
        replace_all: true,
    };
    let json = serde_json::to_string(&edit).expect("serialize");
    assert_eq!(
        serde_json::from_str::<EditFileRequest>(&json).expect("deserialize"),
        edit
    );
}

#[test]
fn shells_serialize_as_snake_case_names() {
    assert_eq!(
        serde_json::to_string(&Shell::PowerShell).expect("serialize"),
        "\"power_shell\""
    );
    assert_eq!(
        serde_json::to_string(&Shell::Auto).expect("serialize"),
        "\"auto\""
    );
    let custom = serde_json::to_string(&Shell::Custom("fish".to_owned())).expect("serialize");
    assert_eq!(
        serde_json::from_str::<Shell>(&custom).expect("deserialize"),
        Shell::Custom("fish".to_owned())
    );
}

#[test]
fn entry_kinds_serialize_as_snake_case_names() {
    assert_eq!(
        serde_json::to_string(&EntryKind::Dir).expect("serialize"),
        "\"dir\""
    );
    assert_eq!(
        serde_json::to_string(&EntryKind::Symlink).expect("serialize"),
        "\"symlink\""
    );
}
