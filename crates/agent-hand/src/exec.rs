use std::{collections::BTreeMap, path::PathBuf, time::Duration};

use serde::{Deserialize, Serialize};

/// What to run.
///
/// Either an argv-style command that is executed directly, without a shell, or a command line
/// that is handed to a shell. The two are exclusive: one request runs one command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum ExecProgram {
    /// Run `program` with `args` directly. No shell is involved, so no quoting or expansion
    /// happens.
    Argv {
        /// The program to run. Resolved like a normal command: `PATH` is searched.
        program: String,
        /// Arguments, passed one-to-one.
        args: Vec<String>,
    },
    /// Run `line` through a shell.
    ShellLine {
        /// Which shell to use.
        shell: Shell,
        /// The command line, given to the shell unchanged.
        line: String,
    },
}

impl ExecProgram {
    /// A direct argv program.
    pub fn argv(
        program: impl Into<String>,
        args: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        Self::Argv {
            program: program.into(),
            args: args.into_iter().map(Into::into).collect(),
        }
    }

    /// A command line for the auto-selected shell (see [`Shell::Auto`]).
    pub fn shell_line(line: impl Into<String>) -> Self {
        Self::ShellLine {
            shell: Shell::Auto,
            line: line.into(),
        }
    }
}

/// Which shell a [`ExecProgram::ShellLine`] runs in.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Shell {
    /// Use `bash` when it is on `PATH`, otherwise PowerShell (`pwsh`, falling back to
    /// `powershell`). Chosen by the adapter at spawn time.
    #[default]
    Auto,
    /// Use `bash` with `-c`.
    Bash,
    /// Use PowerShell with `-NoProfile -NonInteractive -Command` (`pwsh` when available,
    /// otherwise `powershell`).
    PowerShell,
    /// Use this program with `-c`.
    Custom(String),
}

impl Shell {
    /// Whether the shell is chosen by the adapter rather than named explicitly.
    pub fn is_auto(&self) -> bool {
        matches!(self, Self::Auto)
    }
}

/// How a command ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecStatus {
    /// The process exited on its own. Its code is in [`ExecOutput::exit_code`].
    Completed,
    /// The request's timeout expired first, and the process tree was killed.
    TimedOut,
    /// The cancellation token fired or the caller dropped the future, and the process tree was
    /// killed.
    Cancelled,
}

/// One command to run in a Hand.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecRequest {
    /// What to run.
    pub program: ExecProgram,
    /// Working directory. A relative path is resolved against the hand's root; `None` means the
    /// hand's root itself. Unlike the file operations, this is **not** confined to the root: a
    /// command may run anywhere the process can reach.
    pub cwd: Option<PathBuf>,
    /// Extra environment variables, added on top of the inherited environment.
    pub env: BTreeMap<String, String>,
    /// Bytes written to the process's stdin, after which stdin is closed. `None` gives the
    /// process an empty stdin, so it never waits for input.
    pub stdin: Option<Vec<u8>>,
    /// Give up after this long and kill the process tree. Serialized as whole milliseconds.
    #[serde(default, with = "duration_millis")]
    pub timeout: Option<Duration>,
    /// Keep at most this many bytes from each of stdout and stderr. Bytes beyond it are counted
    /// but not kept. `None` keeps everything.
    pub output_cap_bytes: Option<u64>,
}

impl ExecRequest {
    /// A request that runs `program` directly.
    pub fn new(program: ExecProgram) -> Self {
        Self {
            program,
            cwd: None,
            env: BTreeMap::new(),
            stdin: None,
            timeout: None,
            output_cap_bytes: None,
        }
    }

    /// A request that runs an argv program directly.
    pub fn argv(
        program: impl Into<String>,
        args: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        Self::new(ExecProgram::argv(program, args))
    }

    /// A request that runs a command line through the auto-selected shell.
    pub fn shell_line(line: impl Into<String>) -> Self {
        Self::new(ExecProgram::shell_line(line))
    }

    /// Sets the working directory.
    #[must_use]
    pub fn cwd(mut self, cwd: impl Into<PathBuf>) -> Self {
        self.cwd = Some(cwd.into());
        self
    }

    /// Adds one environment variable.
    #[must_use]
    pub fn env(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.env.insert(key.into(), value.into());
        self
    }

    /// Sets stdin to these bytes.
    #[must_use]
    pub fn stdin(mut self, bytes: impl Into<Vec<u8>>) -> Self {
        self.stdin = Some(bytes.into());
        self
    }

    /// Sets stdin to this text.
    #[must_use]
    pub fn stdin_text(mut self, text: impl Into<String>) -> Self {
        self.stdin = Some(text.into().into_bytes());
        self
    }

    /// Sets a timeout.
    #[must_use]
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// Caps captured stdout and stderr at `bytes` each.
    #[must_use]
    pub fn output_cap(mut self, bytes: u64) -> Self {
        self.output_cap_bytes = Some(bytes);
        self
    }
}

/// The outcome of one command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecOutput {
    /// Whether the process exited on its own, timed out, or was cancelled.
    pub status: ExecStatus,
    /// The process's exit code, when it exited on its own with a code. `None` after a timeout,
    /// a cancellation, or death by signal.
    pub exit_code: Option<i32>,
    /// What the process wrote to stdout.
    pub stdout: CapturedOutput,
    /// What the process wrote to stderr.
    pub stderr: CapturedOutput,
    /// Wall-clock time from spawn to return, in milliseconds.
    pub elapsed_ms: u64,
}

impl ExecOutput {
    /// A completed run of `program` that exited with `exit_code`, captured from `stdout` and
    /// `stderr`.
    ///
    /// Useful for scripting a [`FakeHand`](crate::FakeHand) and for tests.
    pub fn completed(exit_code: i32, stdout: impl Into<String>, stderr: impl Into<String>) -> Self {
        Self {
            status: ExecStatus::Completed,
            exit_code: Some(exit_code),
            stdout: CapturedOutput::whole(stdout),
            stderr: CapturedOutput::whole(stderr),
            elapsed_ms: 0,
        }
    }

    /// Whether the process exited on its own with exit code 0.
    pub fn succeeded(&self) -> bool {
        self.status == ExecStatus::Completed && self.exit_code == Some(0)
    }

    /// Whether the outcome was cut short by a timeout or by cancellation.
    pub fn interrupted(&self) -> bool {
        matches!(self.status, ExecStatus::TimedOut | ExecStatus::Cancelled)
    }
}

/// Output captured from one stream of a process.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturedOutput {
    /// The captured bytes, decoded as UTF-8 with replacement for anything invalid.
    pub text: String,
    /// How many bytes the process wrote to the stream in total, including bytes not kept.
    pub total_bytes: u64,
    /// Whether bytes were dropped because of the request's output cap.
    pub truncated: bool,
    /// The cap that was applied when `truncated` is true, in bytes. `None` otherwise.
    pub truncated_at_bytes: Option<u64>,
}

impl CapturedOutput {
    /// All of `text`, with nothing truncated.
    pub fn whole(text: impl Into<String>) -> Self {
        let text = text.into();
        Self {
            total_bytes: text.len() as u64,
            text,
            truncated: false,
            truncated_at_bytes: None,
        }
    }

    /// Whether nothing was captured and nothing was written.
    pub fn is_empty(&self) -> bool {
        self.text.is_empty() && self.total_bytes == 0
    }
}

pub(crate) mod duration_millis {
    use std::time::Duration;

    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(crate) fn serialize<S: Serializer>(
        value: &Option<Duration>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let millis = value.map(|duration| u64::try_from(duration.as_millis()).unwrap_or(u64::MAX));
        millis.serialize(serializer)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Duration>, D::Error> {
        let millis = Option::<u64>::deserialize(deserializer)?;
        Ok(millis.map(Duration::from_millis))
    }
}
