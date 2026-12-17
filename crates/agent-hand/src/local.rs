//! The local-machine adapter.

use std::{
    ffi::OsString,
    io,
    path::{Path, PathBuf},
    process::{ExitStatus, Stdio},
    sync::{Arc, Mutex, MutexGuard},
    time::{Duration, Instant},
};

use async_trait::async_trait;
#[cfg(windows)]
use process_wrap::tokio::JobObject;
#[cfg(unix)]
use process_wrap::tokio::ProcessGroup;
use process_wrap::tokio::{ChildWrapper, CommandWrap, KillOnDrop};
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWriteExt},
    process::{ChildStdin, Command},
};
use tokio_util::sync::CancellationToken;

use crate::error::HandError;
use crate::exec::{CapturedOutput, ExecOutput, ExecProgram, ExecRequest, ExecStatus, Shell};
use crate::file::{
    DirListing, EditFileRequest, EditOutcome, FileContent, ImageContent, ListDirRequest,
    ReadFileRequest, ReadImageRequest, WriteFileRequest, WriteOutcome,
};
use crate::fsops;
use crate::hand::{Hand, HandKind};
use crate::path::ConfinedRoot;

/// How long to wait for processes a command left behind, after the command itself exited.
///
/// A Hand is disposable, so leftovers are killed rather than waited for indefinitely. This grace
/// only gives them a moment to finish writing to the command's pipes.
const BACKGROUND_GRACE: Duration = Duration::from_millis(1000);

/// How long to read the command's pipes after the tree is dead before giving up on them.
const DRAIN_TIMEOUT: Duration = Duration::from_millis(2000);

/// How long to wait for a killed command to be reaped before abandoning it.
const KILL_TIMEOUT: Duration = Duration::from_millis(2000);

/// How much to read from a pipe at a time.
const READ_CHUNK: usize = 8 * 1024;

/// Which shell a [`LocalHand`] uses for [`Shell::Auto`] command lines.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ShellChoice {
    /// `bash` when it is on `PATH`, otherwise PowerShell.
    #[default]
    Auto,
    /// `bash`; a command line fails with [`HandError::NoShell`] when it is missing.
    Bash,
    /// PowerShell: `pwsh` when it is on `PATH`, otherwise `powershell`.
    PowerShell,
    /// This program, invoked as `<program> -c <line>`.
    Program(String),
}

/// A Hand that runs on the machine the Brain runs on.
///
/// File operations are confined to the root directory; commands are not, and may run anywhere
/// the process can reach. See the crate docs for the invariants.
///
/// Every command is started in its own process tree (a job object on Windows, a process group
/// elsewhere) and killed as a tree when it is cancelled or times out, or when the future is
/// dropped. A command that leaves processes behind after it exits is given a short grace period
/// to finish, after which those leftovers are killed too.
#[derive(Debug, Clone)]
pub struct LocalHand {
    root: ConfinedRoot,
    shell: ShellChoice,
}

impl LocalHand {
    /// Creates a hand rooted at `root`, which must exist and be a directory.
    ///
    /// The root is canonicalized, so later file operations compare canonical paths.
    pub fn new(root: impl Into<PathBuf>) -> Result<Self, HandError> {
        Self::with_shell(root, ShellChoice::Auto)
    }

    /// Creates a hand rooted at `root` with an explicit shell for [`Shell::Auto`] command lines.
    pub fn with_shell(root: impl Into<PathBuf>, shell: ShellChoice) -> Result<Self, HandError> {
        Ok(Self {
            root: ConfinedRoot::new(root)?,
            shell,
        })
    }

    /// The canonical root directory.
    pub fn root(&self) -> &Path {
        self.root.root()
    }

    /// The shell policy used for [`Shell::Auto`] command lines.
    pub fn shell_choice(&self) -> &ShellChoice {
        &self.shell
    }

    /// Resolves a request path against the root, refusing anything that escapes it.
    ///
    /// Exposed so callers can show the path an operation would touch.
    pub fn resolve_path(&self, path: impl AsRef<Path>) -> Result<PathBuf, HandError> {
        self.root.resolve(path.as_ref())
    }
}

#[async_trait]
impl Hand for LocalHand {
    fn kind(&self) -> HandKind {
        HandKind::Local
    }

    async fn exec(
        &self,
        request: ExecRequest,
        cancel: CancellationToken,
    ) -> Result<ExecOutput, HandError> {
        let runtime =
            tokio::runtime::Handle::try_current().map_err(|_| HandError::InvalidExec {
                reason: "exec needs a tokio runtime",
            })?;

        let inner = CancellationToken::new();
        // Dropping this future, however that happens, is a cancellation.
        let _guard = CancelOnDrop::new(inner.clone());

        let mut task = runtime.spawn(run_command(
            self.root.clone(),
            self.shell.clone(),
            request,
            inner.clone(),
        ));

        let joined = tokio::select! {
            biased;
            () = cancel.cancelled() => {
                inner.cancel();
                task.await
            }
            joined = &mut task => joined,
        };

        joined.map_err(|error| HandError::Io {
            path: PathBuf::new(),
            source: io::Error::other(error),
        })?
    }

    async fn read_file(&self, request: ReadFileRequest) -> Result<FileContent, HandError> {
        let root = self.root.clone();
        offload(move || fsops::read_file(&root, &request)).await
    }

    async fn read_image(&self, request: ReadImageRequest) -> Result<ImageContent, HandError> {
        let root = self.root.clone();
        offload(move || fsops::read_image(&root, &request)).await
    }

    async fn write_file(&self, request: WriteFileRequest) -> Result<WriteOutcome, HandError> {
        let root = self.root.clone();
        offload(move || fsops::write_file(&root, &request)).await
    }

    async fn edit_file(&self, request: EditFileRequest) -> Result<EditOutcome, HandError> {
        let root = self.root.clone();
        offload(move || fsops::edit_file(&root, &request)).await
    }

    async fn list_dir(&self, request: ListDirRequest) -> Result<DirListing, HandError> {
        let root = self.root.clone();
        offload(move || fsops::list_dir(&root, &request)).await
    }
}

/// Runs a file operation on the blocking pool when there is a runtime, inline otherwise.
async fn offload<T, F>(operation: F) -> Result<T, HandError>
where
    F: FnOnce() -> Result<T, HandError> + Send + 'static,
    T: Send + 'static,
{
    match tokio::runtime::Handle::try_current() {
        Ok(runtime) => runtime
            .spawn_blocking(operation)
            .await
            .map_err(|error| HandError::Io {
                path: PathBuf::new(),
                source: io::Error::other(error),
            })?,
        Err(_) => operation(),
    }
}

/// Cancels the command when dropped, so a dropped future does not leave a command running.
struct CancelOnDrop {
    token: CancellationToken,
}

impl CancelOnDrop {
    fn new(token: CancellationToken) -> Self {
        Self { token }
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.token.cancel();
    }
}

/// Runs one command to completion, cancellation, or timeout.
///
/// This runs in its own task, so that dropping the caller's future cannot abandon the process
/// tree mid-flight: the drop guard cancels this task, which kills the tree and returns.
async fn run_command(
    root: ConfinedRoot,
    shell: ShellChoice,
    request: ExecRequest,
    cancel: CancellationToken,
) -> Result<ExecOutput, HandError> {
    let started = Instant::now();
    let cwd = resolve_cwd(root.root(), request.cwd.as_deref())?;
    let mut command = build_command(&request.program, &shell)?;

    // A cancellation that arrived before this task ran means the command never starts.
    if cancel.is_cancelled() {
        return Ok(ExecOutput {
            status: ExecStatus::Cancelled,
            exit_code: None,
            stdout: CapturedOutput::default(),
            stderr: CapturedOutput::default(),
            elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        });
    }

    command
        .current_dir(&cwd)
        .envs(&request.env)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut wrap = CommandWrap::from(command);
    wrap.wrap(KillOnDrop);
    #[cfg(windows)]
    wrap.wrap(JobObject);
    #[cfg(unix)]
    wrap.wrap(ProcessGroup::leader());

    let program = describe_program(&request.program);
    let mut child = wrap.spawn().map_err(|source| HandError::Spawn {
        program: program.clone(),
        source,
    })?;

    let cap = request.output_cap_bytes;
    let stdout_sink = Arc::new(Mutex::new(Capture::default()));
    let stderr_sink = Arc::new(Mutex::new(Capture::default()));
    let stdout_task = child
        .stdout()
        .take()
        .map(|pipe| tokio::spawn(pump(pipe, cap, Arc::clone(&stdout_sink))));
    let stderr_task = child
        .stderr()
        .take()
        .map(|pipe| tokio::spawn(pump(pipe, cap, Arc::clone(&stderr_sink))));
    let stdin_task = child
        .stdin()
        .take()
        .map(|pipe| tokio::spawn(feed(pipe, request.stdin)));

    let deadline = request.timeout.map(tokio::time::sleep);
    let waited = tokio::select! {
        biased;
        () = cancel.cancelled() => {
            terminate(&mut child).await;
            Waited::Forced(ExecStatus::Cancelled)
        }
        () = sleep_until_deadline(deadline) => {
            terminate(&mut child).await;
            Waited::Forced(ExecStatus::TimedOut)
        }
        status = wait_for_tree(&mut child) => Waited::Exited(status),
    };

    // The command is finished either way; whatever it left behind is killed with it.
    drop(child);
    if let Some(task) = stdin_task {
        task.abort();
    }
    drain(stdout_task).await;
    drain(stderr_task).await;

    let (status, exit_status) = match waited {
        Waited::Forced(status) => (status, None),
        Waited::Exited(Ok(exit_status)) => (ExecStatus::Completed, Some(exit_status)),
        Waited::Exited(Err(source)) => return Err(HandError::Spawn { program, source }),
    };

    Ok(ExecOutput {
        status,
        exit_code: exit_status.and_then(|exit_status| exit_status.code()),
        stdout: take_capture(&stdout_sink, cap),
        stderr: take_capture(&stderr_sink, cap),
        elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
    })
}

/// How waiting for a command ended.
enum Waited {
    /// The command's own tree finished; this is the direct child's status.
    Exited(io::Result<ExitStatus>),
    /// Cancellation or the timeout won, and the tree was killed.
    Forced(ExecStatus),
}

/// Waits for the command's whole tree, but not forever for processes it left behind.
///
/// The wrappers report completion only once every process in the tree is gone, which never
/// happens for a command that starts a daemon. After [`BACKGROUND_GRACE`], the leftovers are
/// killed.
async fn wait_for_tree(child: &mut Box<dyn ChildWrapper>) -> io::Result<ExitStatus> {
    match tokio::time::timeout(BACKGROUND_GRACE, child.wait()).await {
        Ok(result) => result,
        Err(_) => {
            let _ = child.start_kill();
            match tokio::time::timeout(KILL_TIMEOUT, child.wait()).await {
                Ok(result) => result,
                Err(_) => Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "the command's process tree did not exit after being killed",
                )),
            }
        }
    }
}

/// Kills the command's whole process tree and waits for it to be reaped.
async fn terminate(child: &mut Box<dyn ChildWrapper>) {
    let _ = child.start_kill();
    let _ = tokio::time::timeout(KILL_TIMEOUT, child.wait()).await;
}

/// Awaits the deadline, or never resolves when there is none, so `select!` stays uniform.
async fn sleep_until_deadline(deadline: Option<tokio::time::Sleep>) {
    match deadline {
        Some(deadline) => deadline.await,
        None => std::future::pending().await,
    }
}

/// Reads a pipe to the end, keeping at most `cap` bytes.
async fn pump<R>(mut pipe: R, cap: Option<u64>, sink: Arc<Mutex<Capture>>)
where
    R: AsyncRead + Unpin,
{
    let mut buffer = [0u8; READ_CHUNK];
    loop {
        match pipe.read(&mut buffer).await {
            Ok(0) => break,
            Ok(read) => {
                let mut capture = lock(&sink);
                capture.push(&buffer[..read], cap);
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => break,
        }
    }
}

/// Writes the request's stdin, then closes it.
async fn feed(mut pipe: ChildStdin, input: Option<Vec<u8>>) {
    if let Some(input) = input {
        let _ = pipe.write_all(&input).await;
    }
    let _ = pipe.shutdown().await;
}

/// Waits for a pipe's reader, bounded, then gives up on the rest.
async fn drain(task: Option<tokio::task::JoinHandle<()>>) {
    if let Some(task) = task {
        // A pipe that never reaches end-of-file is abandoned with the timeout; the task dies
        // with the runtime rather than holding the hand open.
        let _ = tokio::time::timeout(DRAIN_TIMEOUT, task).await;
    }
}

/// Bytes captured from one pipe.
#[derive(Debug, Default)]
struct Capture {
    kept: Vec<u8>,
    total: u64,
    truncated: bool,
}

impl Capture {
    fn push(&mut self, bytes: &[u8], cap: Option<u64>) {
        self.total = self.total.saturating_add(bytes.len() as u64);
        let room = match cap {
            None => bytes.len(),
            Some(cap) => {
                let kept = self.kept.len() as u64;
                usize::try_from(cap.saturating_sub(kept)).unwrap_or(usize::MAX)
            }
        };
        let keep = room.min(bytes.len());
        self.kept.extend_from_slice(&bytes[..keep]);
        if keep < bytes.len() {
            self.truncated = true;
        }
    }
}

/// Turns a capture into output, decoding as UTF-8 with replacement.
fn take_capture(sink: &Arc<Mutex<Capture>>, cap: Option<u64>) -> CapturedOutput {
    let capture = std::mem::take(&mut *lock(sink));
    CapturedOutput {
        text: String::from_utf8_lossy(&capture.kept).into_owned(),
        total_bytes: capture.total,
        truncated: capture.truncated,
        truncated_at_bytes: capture.truncated.then_some(cap).flatten(),
    }
}

/// Locks a capture, ignoring poisoning: a panic in a pipe task must not lose the output.
fn lock(sink: &Arc<Mutex<Capture>>) -> MutexGuard<'_, Capture> {
    match sink.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// The working directory for a command: the request's, resolved against the root if relative.
fn resolve_cwd(root: &Path, requested: Option<&Path>) -> Result<PathBuf, HandError> {
    let Some(requested) = requested else {
        return Ok(root.to_path_buf());
    };
    let cwd = if requested.is_absolute() {
        requested.to_path_buf()
    } else {
        root.join(requested)
    };
    if !cwd.is_dir() {
        return Err(HandError::NotFound { path: cwd });
    }
    Ok(cwd)
}

/// A shell resolved to a program and the arguments that precede the command line.
struct ResolvedShell {
    program: OsString,
    prefix_args: Vec<String>,
}

impl ResolvedShell {
    fn unix_shell(program: impl Into<OsString>) -> Self {
        Self {
            program: program.into(),
            prefix_args: vec!["-c".to_owned()],
        }
    }

    fn powershell(program: impl Into<OsString>) -> Self {
        Self {
            program: program.into(),
            prefix_args: vec![
                "-NoProfile".to_owned(),
                "-NonInteractive".to_owned(),
                "-Command".to_owned(),
            ],
        }
    }
}

/// Resolves the shell a [`Shell`] names, or the one [`Shell::Auto`] selects here.
fn resolve_shell(shell: &Shell, choice: &ShellChoice) -> Result<ResolvedShell, HandError> {
    let named_bash = || match find_bash() {
        // The full path matters on Windows: `Command::new("bash")` searches the system
        // directory before PATH and would pick the WSL launcher stub (System32\bash.exe)
        // over a working Git Bash earlier on PATH.
        Some(program) => Ok(ResolvedShell::unix_shell(program.into_os_string())),
        None => Err(HandError::NoShell),
    };

    match shell {
        Shell::Bash => named_bash(),
        Shell::PowerShell => powershell_shell(),
        // A named program is taken at its word: a bad one becomes a spawn error with its name.
        Shell::Custom(program) => Ok(ResolvedShell::unix_shell(program.clone())),
        Shell::Auto => match choice {
            ShellChoice::Bash => named_bash(),
            ShellChoice::PowerShell => powershell_shell(),
            ShellChoice::Program(program) => Ok(ResolvedShell::unix_shell(program.clone())),
            ShellChoice::Auto => named_bash().or_else(|_| powershell_shell()),
        },
    }
}

/// `pwsh` when it is on `PATH`, otherwise `powershell`, otherwise no shell at all.
fn powershell_shell() -> Result<ResolvedShell, HandError> {
    if let Some(program) = find_on_path("pwsh") {
        Ok(ResolvedShell::powershell(program.into_os_string()))
    } else if let Some(program) = find_on_path("powershell") {
        Ok(ResolvedShell::powershell(program.into_os_string()))
    } else {
        Err(HandError::NoShell)
    }
}

/// A `bash` on `PATH`, skipping the Windows WSL launcher stubs.
///
/// Windows ships `System32\bash.exe` (and a WindowsApps alias) as the WSL launcher even when no
/// distribution is installed; it fails every command line, so it is not a usable `bash`.
fn find_bash() -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .filter_map(|directory| program_in_directory(&directory, "bash"))
        .find(|candidate| !is_wsl_launcher(candidate))
}

/// Whether a `bash` found on `PATH` is a Windows WSL launcher stub rather than a usable shell.
#[cfg(windows)]
fn is_wsl_launcher(candidate: &Path) -> bool {
    let lower = candidate.to_string_lossy().to_lowercase();
    if lower.contains("\\windowsapps\\") {
        return true;
    }
    candidate
        .parent()
        .and_then(|parent| parent.file_name())
        .is_some_and(|name| name.eq_ignore_ascii_case("System32"))
}

/// Only Windows has WSL launcher stubs.
#[cfg(not(windows))]
fn is_wsl_launcher(_candidate: &Path) -> bool {
    false
}

/// The first executable named `program` on `PATH`, in `PATH` order.
///
/// On Windows the platform's executable extensions are tried as well, so `bash` finds
/// `bash.exe`.
fn find_on_path(program: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).find_map(|directory| program_in_directory(&directory, program))
}

/// The executable for `program` in `directory`, if there is one.
#[cfg(windows)]
fn program_in_directory(directory: &Path, program: &str) -> Option<PathBuf> {
    let bare = directory.join(program);
    if bare.is_file() {
        return Some(bare);
    }
    let extensions = std::env::var_os("PATHEXT")
        .map(|value| value.to_string_lossy().into_owned())
        .unwrap_or_else(|| ".COM;.EXE;.BAT;.CMD".to_owned());
    extensions
        .split(';')
        .filter(|extension| !extension.is_empty())
        .map(|extension| directory.join(format!("{program}{extension}")))
        .find(|candidate| candidate.is_file())
}

/// The executable for `program` in `directory`, if there is one.
#[cfg(not(windows))]
fn program_in_directory(directory: &Path, program: &str) -> Option<PathBuf> {
    let candidate = directory.join(program);
    candidate.is_file().then_some(candidate)
}

/// Builds the spawnable command for a request.
fn build_command(program: &ExecProgram, shell_choice: &ShellChoice) -> Result<Command, HandError> {
    match program {
        ExecProgram::Argv { program, args } => {
            if program.is_empty() {
                return Err(HandError::InvalidExec {
                    reason: "the program is empty",
                });
            }
            let mut command = Command::new(program);
            command.args(args);
            Ok(command)
        }
        ExecProgram::ShellLine { shell, line } => {
            let resolved = resolve_shell(shell, shell_choice)?;
            let mut command = Command::new(&resolved.program);
            command.args(&resolved.prefix_args).arg(line);
            Ok(command)
        }
    }
}

/// A human-readable name for the program, for error messages.
fn describe_program(program: &ExecProgram) -> String {
    match program {
        ExecProgram::Argv { program, .. } => program.clone(),
        ExecProgram::ShellLine { .. } => "shell".to_owned(),
    }
}
