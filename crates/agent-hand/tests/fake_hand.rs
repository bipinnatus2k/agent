//! The scripted test double, exercised the way another crate's tests would use it.

mod common;

use agent_hand::{
    EditFileRequest, EditOutcome, ExecOutput, ExecRequest, FakeCall, FakeHand, Hand, HandError,
    HandKind, ReadFileRequest, WriteFileRequest, WriteOutcome,
};

#[tokio::test]
async fn the_fake_replays_scripted_replies_in_order() {
    let hand = FakeHand::new();
    hand.script_exec(Ok(ExecOutput::completed(0, "first", "")));
    hand.script_exec(Ok(ExecOutput::completed(1, "", "second")));

    let first = hand
        .exec(ExecRequest::shell_line("one"), Default::default())
        .await
        .expect("first scripted reply");
    assert_eq!(first.stdout.text, "first");

    let second = hand
        .exec(ExecRequest::shell_line("two"), Default::default())
        .await
        .expect("second scripted reply");
    assert_eq!(second.stderr.text, "second");
    assert_eq!(second.exit_code, Some(1));
}

#[tokio::test]
async fn the_fake_records_every_request() {
    let hand = FakeHand::new();
    hand.script_exec(Ok(ExecOutput::completed(0, "", "")));
    hand.script_write_file(Ok(WriteOutcome {
        path: "a.txt".into(),
        bytes_written: 3,
        created: true,
        created_dirs: Vec::new(),
    }));

    let request = ExecRequest::argv("ls", ["-l"]).env("KEY", "value");
    hand.exec(request.clone(), Default::default())
        .await
        .expect("scripted exec");
    hand.write_file(WriteFileRequest {
        path: "a.txt".into(),
        contents: "abc".to_owned(),
        create_parents: true,
    })
    .await
    .expect("scripted write");

    let calls = hand.calls();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0], FakeCall::Exec(request));
    assert_eq!(calls[0].operation(), "exec");
    assert_eq!(calls[1].operation(), "write_file");
    assert_eq!(hand.call_count(), 2);

    hand.clear_calls();
    assert_eq!(hand.call_count(), 0);
}

#[tokio::test]
async fn the_fake_hands_out_scripted_errors() {
    let hand = FakeHand::new();
    hand.script_read_file(Err(HandError::NotFound {
        path: "gone.txt".into(),
    }));

    let result = hand
        .read_file(ReadFileRequest {
            path: "gone.txt".into(),
            lines: None,
        })
        .await;
    assert!(matches!(result, Err(HandError::NotFound { .. })));
}

#[tokio::test]
async fn the_fake_reports_unscripted_calls_and_consumes_nothing() {
    let hand = FakeHand::new();

    let result = hand
        .edit_file(EditFileRequest {
            path: "a.txt".into(),
            old: "a".to_owned(),
            new: "b".to_owned(),
            replace_all: false,
        })
        .await;
    match result {
        Err(HandError::NotScripted { operation }) => assert_eq!(operation, "edit_file"),
        other => panic!("expected NotScripted, got {other:?}"),
    }

    // The failed call was still recorded, and the other queues are untouched.
    assert_eq!(hand.call_count(), 1);
    let pending = hand.pending_replies();
    assert_eq!(pending.exec, 0);
    assert_eq!(pending.edit_file, 0);
}

#[tokio::test]
async fn the_fake_reports_a_scriptable_kind() {
    let fake = FakeHand::new();
    assert_eq!(fake.kind(), HandKind::Fake);

    let custom = FakeHand::new().with_kind(HandKind::Local);
    assert_eq!(custom.kind(), HandKind::Local);
}

#[tokio::test]
async fn the_fake_counts_remaining_replies() {
    let hand = FakeHand::new();
    hand.script_edit_file(Ok(EditOutcome {
        path: "a.txt".into(),
        replacements: 1,
    }));
    hand.script_edit_file(Ok(EditOutcome {
        path: "a.txt".into(),
        replacements: 2,
    }));

    assert_eq!(hand.pending_replies().edit_file, 2);
    hand.edit_file(EditFileRequest {
        path: "a.txt".into(),
        old: "a".to_owned(),
        new: "b".to_owned(),
        replace_all: true,
    })
    .await
    .expect("first edit reply");
    assert_eq!(hand.pending_replies().edit_file, 1);
}

/// The trait must be usable as a trait object, since the runtime holds one kind or another.
#[tokio::test]
async fn the_fake_works_behind_the_trait_object() {
    let fake = FakeHand::new();
    fake.script_exec(Ok(ExecOutput::completed(0, "via trait object", "")));
    let hand: &dyn Hand = &fake;
    let output = hand
        .exec(ExecRequest::shell_line("x"), Default::default())
        .await
        .expect("scripted exec");
    assert_eq!(output.stdout.text, "via trait object");
    assert_eq!(fake.call_count(), 1);
}

/// Scripting is callable through a shared reference, so a test can keep the fake around.
#[tokio::test]
async fn the_fake_is_usable_through_an_arc() {
    use std::sync::Arc;

    let hand = Arc::new(FakeHand::new());
    hand.script_exec(Ok(ExecOutput::completed(0, "shared", "")));

    let cloned = Arc::clone(&hand);
    let output = tokio::spawn(async move {
        cloned
            .exec(ExecRequest::shell_line("x"), Default::default())
            .await
    })
    .await
    .expect("join")
    .expect("scripted exec");
    assert_eq!(output.stdout.text, "shared");
    assert_eq!(hand.call_count(), 1);
}
