//! Exec under duress: timeouts, cancellation, output caps, drops, and leftovers.

mod common;

use std::time::{Duration, Instant};

use agent_hand::{ExecRequest, ExecStatus, Hand};
use common::{TempRoot, shell, with_deadline};
use tokio_util::sync::CancellationToken;

/// A request that sleeps for `seconds` through whichever shell exists.
fn sleep_request(seconds: u32) -> Option<ExecRequest> {
    shell(
        &format!("sleep {seconds}"),
        &format!("Start-Sleep -Seconds {seconds}"),
    )
    .map(|invocation| invocation.into_request())
}

#[tokio::test]
async fn a_timeout_kills_the_command_and_says_so() {
    let root = TempRoot::new("exec-timeout");
    let hand = root.hand();

    let Some(request) = sleep_request(30) else {
        eprintln!("skipping: no usable shell");
        return;
    };
    let request = request.timeout(Duration::from_millis(300));

    let started = Instant::now();
    let output = with_deadline(
        "exec with timeout",
        60,
        hand.exec(request, Default::default()),
    )
    .await
    .expect("exec");
    let elapsed = started.elapsed();

    assert_eq!(output.status, ExecStatus::TimedOut, "{output:?}");
    assert_eq!(output.exit_code, None, "{output:?}");
    assert!(output.interrupted());
    assert!(!output.succeeded());
    assert!(elapsed < Duration::from_secs(15), "took {elapsed:?}");
}

#[tokio::test]
async fn a_timed_out_command_leaves_its_process_tree_dead() {
    let root = TempRoot::new("exec-timeout-tree");
    let hand = root.hand();

    // The background subshell writes a marker after a second. If the timeout killed only the
    // direct child, the subshell would survive and write it.
    let Some(request) = shell(
        "( sleep 1; printf late > marker.txt ) & sleep 30",
        "Start-Job { Start-Sleep -Seconds 1; 'late' | Out-File marker.txt } | Out-Null; Start-Sleep -Seconds 30",
    ) else {
        eprintln!("skipping: no usable shell");
        return;
    };
    let request = request.into_request().timeout(Duration::from_millis(300));

    let output = with_deadline(
        "exec with timeout",
        60,
        hand.exec(request, Default::default()),
    )
    .await
    .expect("exec");
    assert_eq!(output.status, ExecStatus::TimedOut, "{output:?}");

    // Give the survivor every chance to prove it lived.
    tokio::time::sleep(Duration::from_millis(2000)).await;
    assert!(
        !root.path().join("marker.txt").exists(),
        "a process outlived the timeout"
    );
}

#[tokio::test]
async fn cancellation_stops_a_long_command_promptly() {
    let root = TempRoot::new("exec-cancel");
    let hand = root.hand();

    let Some(request) = sleep_request(30) else {
        eprintln!("skipping: no usable shell");
        return;
    };

    let cancel = CancellationToken::new();
    let token = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(300)).await;
        token.cancel();
    });

    let started = Instant::now();
    let output = with_deadline("cancelled exec", 60, hand.exec(request, cancel))
        .await
        .expect("exec");
    let elapsed = started.elapsed();

    assert_eq!(output.status, ExecStatus::Cancelled, "{output:?}");
    assert!(output.interrupted());
    assert!(elapsed < Duration::from_secs(15), "took {elapsed:?}");
}

#[tokio::test]
async fn cancellation_kills_the_whole_process_tree() {
    let root = TempRoot::new("exec-cancel-tree");
    let hand = root.hand();

    let Some(request) = shell(
        "( sleep 1; printf late > marker.txt ) & sleep 30",
        "Start-Job { Start-Sleep -Seconds 1; 'late' | Out-File marker.txt } | Out-Null; Start-Sleep -Seconds 30",
    ) else {
        eprintln!("skipping: no usable shell");
        return;
    };

    let cancel = CancellationToken::new();
    let token = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(300)).await;
        token.cancel();
    });

    let output = with_deadline(
        "cancelled exec",
        60,
        hand.exec(request.into_request(), cancel),
    )
    .await
    .expect("exec");
    assert_eq!(output.status, ExecStatus::Cancelled, "{output:?}");

    tokio::time::sleep(Duration::from_millis(2000)).await;
    assert!(
        !root.path().join("marker.txt").exists(),
        "a process outlived the cancellation"
    );
}

#[tokio::test]
async fn an_already_cancelled_token_does_not_run_the_command() {
    let root = TempRoot::new("exec-cancel-first");
    let hand = root.hand();

    let Some(invocation) = shell("printf ran", "Write-Output -NoNewline 'ran'") else {
        eprintln!("skipping: no usable shell");
        return;
    };
    let cancel = CancellationToken::new();
    cancel.cancel();

    let started = Instant::now();
    let output = with_deadline(
        "pre-cancelled exec",
        60,
        hand.exec(invocation.into_request(), cancel),
    )
    .await
    .expect("exec");
    assert_eq!(output.status, ExecStatus::Cancelled, "{output:?}");
    assert!(
        !output.stdout.text.contains("ran"),
        "a pre-cancelled request must not produce output: {output:?}"
    );
    assert!(started.elapsed() < Duration::from_secs(15));
}

#[tokio::test]
async fn an_idle_token_does_not_cancel_a_quick_command() {
    let root = TempRoot::new("exec-idle-token");
    let hand = root.hand();

    let Some(invocation) = shell("printf ok", "Write-Output -NoNewline 'ok'") else {
        eprintln!("skipping: no usable shell");
        return;
    };

    let output = with_deadline(
        "exec",
        60,
        hand.exec(invocation.into_request(), Default::default()),
    )
    .await
    .expect("exec");
    assert_eq!(output.status, ExecStatus::Completed, "{output:?}");
    assert!(output.stdout.text.contains("ok"), "{output:?}");
}

#[tokio::test]
async fn output_is_capped_and_truncation_reported() {
    let root = TempRoot::new("exec-cap");
    let hand = root.hand();

    let Some(invocation) = shell(
        "head -c 4096 /dev/zero | tr '\\0' 'a'",
        "[Console]::Out.Write(('a' * 4096))",
    ) else {
        eprintln!("skipping: no usable shell");
        return;
    };
    let request = invocation.into_request().output_cap(1000);

    let output = with_deadline("capped exec", 60, hand.exec(request, Default::default()))
        .await
        .expect("exec");
    assert_eq!(output.stdout.text.len(), 1000, "{output:?}");
    assert!(output.stdout.truncated);
    assert_eq!(output.stdout.truncated_at_bytes, Some(1000));
    assert!(
        output.stdout.total_bytes >= 4096,
        "the total must count bytes beyond the cap: {output:?}"
    );
    assert!(!output.stderr.truncated);
    assert_eq!(output.stderr.truncated_at_bytes, None);
}

#[tokio::test]
async fn a_cap_larger_than_the_output_truncates_nothing() {
    let root = TempRoot::new("exec-cap-large");
    let hand = root.hand();

    let Some(invocation) = shell("printf small", "Write-Output -NoNewline 'small'") else {
        eprintln!("skipping: no usable shell");
        return;
    };
    let request = invocation.into_request().output_cap(1024 * 1024);

    let output = with_deadline("exec", 60, hand.exec(request, Default::default()))
        .await
        .expect("exec");
    assert!(!output.stdout.truncated, "{output:?}");
    assert_eq!(output.stdout.truncated_at_bytes, None);
    assert!(output.stdout.text.contains("small"), "{output:?}");
}

#[tokio::test]
async fn a_capped_run_still_drains_the_rest_of_the_stream() {
    let root = TempRoot::new("exec-cap-drain");
    let hand = root.hand();

    // Enough output to fill a pipe buffer many times over: if the reader stopped at the cap, the
    // writer would block and the command would never finish.
    let Some(invocation) = shell(
        "i=0; while [ $i -lt 20000 ]; do printf '0123456789abcdef'; i=$((i+1)); done",
        "1..20000 | ForEach-Object { [Console]::Out.Write('0123456789abcdef') }",
    ) else {
        eprintln!("skipping: no usable shell");
        return;
    };
    let request = invocation.into_request().output_cap(64);

    let output = with_deadline("capped exec", 120, hand.exec(request, Default::default()))
        .await
        .expect("exec");
    assert_eq!(output.status, ExecStatus::Completed, "{output:?}");
    assert_eq!(output.stdout.text.len(), 64, "{output:?}");
    assert!(output.stdout.truncated);
    assert!(
        output.stdout.total_bytes >= 20000 * 16,
        "all written bytes should be counted: {}",
        output.stdout.total_bytes
    );
}

#[tokio::test]
async fn a_command_that_leaves_a_child_behind_still_finishes() {
    let root = TempRoot::new("exec-background");
    let hand = root.hand();

    // The command exits immediately, but its background child holds the pipes. The hand must not
    // wait for that child forever.
    let Some(invocation) = shell(
        "printf started; sleep 60 & printf ' done'",
        "Write-Output -NoNewline 'started'",
    ) else {
        eprintln!("skipping: no usable shell");
        return;
    };
    let request = invocation.into_request().timeout(Duration::from_secs(60));

    let started = Instant::now();
    let output = with_deadline(
        "exec with leftover",
        120,
        hand.exec(request, Default::default()),
    )
    .await
    .expect("exec");
    assert_eq!(output.status, ExecStatus::Completed, "{output:?}");
    assert!(output.stdout.text.contains("started"), "{output:?}");
    assert!(
        started.elapsed() < Duration::from_secs(30),
        "a background child held the hand open for {:?}",
        started.elapsed()
    );
}

#[tokio::test]
async fn dropping_the_exec_future_stops_the_command() {
    let root = TempRoot::new("exec-drop");
    let hand = root.hand();

    let Some(request) = sleep_request(30) else {
        eprintln!("skipping: no usable shell");
        return;
    };

    let started = Instant::now();
    let handle = tokio::spawn(async move { hand.exec(request, Default::default()).await });
    tokio::time::sleep(Duration::from_millis(300)).await;
    handle.abort();
    let _ = handle.await;

    assert!(
        started.elapsed() < Duration::from_secs(15),
        "dropping the future took {:?}",
        started.elapsed()
    );
}
