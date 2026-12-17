//! Exec: stdin, environment, exit codes, stream separation, and the shape of a result.

mod common;

use agent_hand::{ExecProgram, ExecRequest, ExecStatus, Hand, Shell};
use common::{TempRoot, shell, with_deadline};

#[tokio::test]
async fn streams_are_captured_and_separated() {
    let root = TempRoot::new("exec-streams");
    let hand = root.hand();

    let Some(invocation) = shell(
        "printf 'to stdout\\n'; printf 'to stderr\\n' >&2",
        "[Console]::Out.WriteLine('to stdout'); [Console]::Error.WriteLine('to stderr')",
    ) else {
        eprintln!("skipping: no usable shell");
        return;
    };

    let output = with_deadline(
        "exec",
        60,
        hand.exec(invocation.into_request(), Default::default()),
    )
    .await
    .expect("exec shell");
    assert_eq!(output.status, ExecStatus::Completed);
    assert_eq!(output.exit_code, Some(0), "{output:?}");
    assert!(output.stdout.text.contains("to stdout"), "{output:?}");
    assert!(!output.stdout.text.contains("to stderr"), "{output:?}");
    assert!(output.stderr.text.contains("to stderr"), "{output:?}");
    assert!(!output.stderr.text.contains("to stdout"), "{output:?}");
    assert!(output.succeeded());
    assert!(!output.interrupted());
}

#[tokio::test]
async fn stdin_is_delivered_and_then_closed() {
    let root = TempRoot::new("exec-stdin");
    let hand = root.hand();

    let Some(invocation) = shell("cat", "$input | Out-String") else {
        eprintln!("skipping: no usable shell");
        return;
    };
    let request = invocation.into_request().stdin_text("piped in\n");

    let output = with_deadline(
        "exec with stdin",
        60,
        hand.exec(request, Default::default()),
    )
    .await
    .expect("exec");
    assert_eq!(output.exit_code, Some(0), "{output:?}");
    assert!(
        output.stdout.text.contains("piped in"),
        "the piped bytes did not reach the command: {output:?}"
    );
}

#[tokio::test]
async fn an_empty_stdin_is_closed_so_commands_do_not_hang() {
    let root = TempRoot::new("exec-empty-stdin");
    let hand = root.hand();

    // `cat` would block forever if stdin were left open.
    let Some(invocation) = shell("cat", "$input | Out-String") else {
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
    assert!(output.stdout.text.trim().is_empty(), "{output:?}");
}

#[tokio::test]
async fn environment_variables_are_passed_through() {
    let root = TempRoot::new("exec-env");
    let hand = root.hand();

    let Some(invocation) = shell(
        "printf '%s' \"$AGENT_HAND_TEST_VALUE\"",
        "$env:AGENT_HAND_TEST_VALUE",
    ) else {
        eprintln!("skipping: no usable shell");
        return;
    };
    let request = invocation
        .into_request()
        .env("AGENT_HAND_TEST_VALUE", "value-42");

    let output = with_deadline("exec", 60, hand.exec(request, Default::default()))
        .await
        .expect("exec");
    assert_eq!(output.exit_code, Some(0), "{output:?}");
    assert!(
        output.stdout.text.contains("value-42"),
        "the environment variable did not reach the command: {output:?}"
    );
}

#[tokio::test]
async fn environment_variables_reach_argv_commands() {
    let root = TempRoot::new("exec-env-argv");
    let hand = root.hand();

    // A tiny argv program that prints one variable: `cmd` on Windows, `sh` elsewhere. Both are
    // part of the base OS, so this path does not depend on the user's shell at all.
    #[cfg(windows)]
    let (program, args) = ("cmd", vec!["/c", "echo %AGENT_HAND_ARGV_VALUE%"]);
    #[cfg(not(windows))]
    let (program, args) = ("sh", vec!["-c", "printf %s \"$AGENT_HAND_ARGV_VALUE\""]);

    let output = with_deadline(
        "exec argv",
        60,
        hand.exec(
            ExecRequest::argv(program, args).env("AGENT_HAND_ARGV_VALUE", "argv-value"),
            Default::default(),
        ),
    )
    .await
    .expect("exec argv");
    assert_eq!(output.exit_code, Some(0), "{output:?}");
    assert!(output.stdout.text.contains("argv-value"), "{output:?}");
}

#[tokio::test]
async fn the_working_directory_is_honoured() {
    let root = TempRoot::new("exec-cwd");
    std::fs::create_dir_all(root.path().join("sub")).expect("create sub");
    let hand = root.hand();

    // Print the working directory without depending on the user's shell: `pwd` is a real
    // program on Unix, and `cmd`'s `cd` does the same on Windows.
    #[cfg(windows)]
    let program = "cmd";
    #[cfg(windows)]
    let args: Vec<&str> = vec!["/c", "cd"];
    #[cfg(not(windows))]
    let program = "pwd";
    #[cfg(not(windows))]
    let args: Vec<&str> = Vec::new();

    let output = with_deadline(
        "exec cwd",
        60,
        hand.exec(
            ExecRequest::argv(program, args.iter().copied()).cwd("sub"),
            Default::default(),
        ),
    )
    .await
    .expect("exec in sub");
    assert_eq!(output.exit_code, Some(0), "{output:?}");
    let reported = output.stdout.text.trim();
    assert!(
        reported.ends_with("sub") || reported.replace('\\', "/").ends_with("/sub"),
        "the command did not run in the requested directory: {reported:?}"
    );

    // A missing working directory is a clear error rather than a command run elsewhere.
    let missing = hand
        .exec(
            ExecRequest::argv(program, args.iter().copied()).cwd("no-such-dir"),
            Default::default(),
        )
        .await;
    assert!(matches!(
        missing,
        Err(agent_hand::HandError::NotFound { .. })
    ));
}

#[tokio::test]
async fn a_nonzero_exit_code_is_an_outcome_not_an_error() {
    let root = TempRoot::new("exec-exit");
    let hand = root.hand();

    let Some(invocation) = shell("exit 3", "exit 3") else {
        eprintln!("skipping: no usable shell");
        return;
    };

    let output = with_deadline(
        "exec",
        60,
        hand.exec(invocation.into_request(), Default::default()),
    )
    .await
    .expect("a failing command is still an outcome");
    assert_eq!(output.status, ExecStatus::Completed);
    assert_eq!(output.exit_code, Some(3), "{output:?}");
    assert!(!output.succeeded());
    assert!(!output.interrupted());
}

#[tokio::test]
async fn a_whitespace_line_still_runs() {
    let root = TempRoot::new("exec-empty-argv");
    let hand = root.hand();

    let result = hand
        .exec(ExecRequest::argv("", ["-x"]), Default::default())
        .await;
    assert!(matches!(
        result,
        Err(agent_hand::HandError::InvalidExec { .. })
    ));
}

#[tokio::test]
async fn a_program_that_does_not_exist_is_a_spawn_error() {
    let root = TempRoot::new("exec-missing-program");
    let hand = root.hand();

    let result = hand
        .exec(
            ExecRequest::argv("agent-hand-definitely-not-a-program", ["-x"]),
            Default::default(),
        )
        .await;
    assert!(matches!(result, Err(agent_hand::HandError::Spawn { .. })));
}

#[tokio::test]
async fn exec_reports_the_local_kind() {
    use agent_hand::HandKind;

    let root = TempRoot::new("exec-kind");
    let hand = root.hand();
    assert_eq!(hand.kind(), HandKind::Local);
}

/// `ShellChoice` is part of the public surface; cover its defaulting.
#[test]
fn the_shell_choice_defaults_to_auto() {
    assert_eq!(
        agent_hand::ShellChoice::default(),
        agent_hand::ShellChoice::Auto
    );
}

/// `ShellChoice::Auto` must pick a shell that actually works. On Windows this is the
/// regression test for picking the WSL launcher stub from System32 over a working Git Bash.
#[tokio::test]
async fn the_auto_shell_runs_a_line() {
    let root = TempRoot::new("exec-auto-shell");
    let hand = root.hand();

    let request = ExecRequest::new(ExecProgram::ShellLine {
        shell: Shell::Auto,
        line: "echo auto-shell-ok".to_owned(),
    });
    let output = match with_deadline("exec", 60, hand.exec(request, Default::default())).await {
        Ok(output) => output,
        Err(agent_hand::HandError::NoShell) => {
            eprintln!("skipping: no shell is available for ShellChoice::Auto");
            return;
        }
        Err(other) => panic!("the auto shell could not be started: {other:?}"),
    };
    assert_eq!(output.exit_code, Some(0), "{output:?}");
    assert!(output.stdout.text.contains("auto-shell-ok"), "{output:?}");
}

#[tokio::test]
async fn an_explicit_shell_program_runs_a_line() {
    let root = TempRoot::new("exec-custom-shell");
    let Some(bash) = common::working_bash() else {
        eprintln!("skipping: no working bash");
        return;
    };
    let hand = root.hand_with_shell(agent_hand::ShellChoice::Program(bash.display().to_string()));

    let request = ExecRequest::new(ExecProgram::ShellLine {
        shell: Shell::Auto,
        line: "printf 'from bash'".to_owned(),
    });
    let output = with_deadline("exec", 60, hand.exec(request, Default::default()))
        .await
        .expect("exec");
    assert_eq!(output.exit_code, Some(0), "{output:?}");
    assert!(output.stdout.text.contains("from bash"), "{output:?}");
}
