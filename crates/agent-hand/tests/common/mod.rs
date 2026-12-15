//! Shared helpers and temp-directory management for the integration tests.
//!
//! Every test gets its own directory under `std::env::temp_dir()`, and this module owns it, so a
//! test can never remove anything outside a directory it created itself.
//!
//! Shell detection is deliberately runtime-based: a `bash` on `PATH` may be the Windows WSL
//! launcher, which exists everywhere and runs nothing without a distribution, so the helpers
//! below pick the first shell that actually answers.

#![allow(dead_code)]

use std::{
    path::{Path, PathBuf},
    process::Stdio,
    sync::OnceLock,
    sync::atomic::{AtomicU64, Ordering},
};

use agent_hand::{Hand, LocalHand, ShellChoice};

/// A temp directory that is removed when the guard is dropped.
///
/// The name carries the process id and a counter, so concurrent test binaries cannot collide.
pub struct TempRoot {
    path: PathBuf,
}

impl TempRoot {
    pub fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let unique = format!(
            "agent-hand-{}-{}-{}",
            label,
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        );
        let path = std::env::temp_dir().join(unique);
        std::fs::create_dir_all(&path).expect("create temp root");
        Self { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Writes `contents` to `relative` inside the root, creating parents.
    pub fn write(&self, relative: &str, contents: impl AsRef<[u8]>) -> PathBuf {
        let path = self.path.join(relative);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create parent");
        }
        std::fs::write(&path, contents).expect("write fixture");
        path
    }

    /// Reads `relative` inside the root back as text.
    pub fn read(&self, relative: &str) -> String {
        std::fs::read_to_string(self.path.join(relative)).expect("read fixture")
    }

    /// A hand rooted here, with the default shell choice.
    pub fn hand(&self) -> LocalHand {
        LocalHand::new(&self.path).expect("create local hand")
    }

    /// A hand rooted here, with an explicit shell choice.
    pub fn hand_with_shell(&self, shell: ShellChoice) -> LocalHand {
        LocalHand::with_shell(&self.path, shell).expect("create local hand")
    }
}

impl Drop for TempRoot {
    fn drop(&mut self) {
        // Only ever remove the directory this guard created.
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// The first `bash` on `PATH` that answers `-c`, cached for the whole test binary.
///
/// Returns `None` when `bash` is missing or is only the WSL launcher stub.
pub fn working_bash() -> Option<&'static PathBuf> {
    static CACHE: OnceLock<Option<PathBuf>> = OnceLock::new();
    CACHE
        .get_or_init(|| find_working(&["bash", "bash.exe"], &["-c", "exit 0"]))
        .as_ref()
}

/// The first PowerShell on `PATH` that answers a command, cached for the whole test binary.
pub fn working_powershell() -> Option<&'static PathBuf> {
    static CACHE: OnceLock<Option<PathBuf>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            find_working(
                &["pwsh", "pwsh.exe", "powershell", "powershell.exe"],
                &["-NoProfile", "-NonInteractive", "-Command", "exit 0"],
            )
        })
        .as_ref()
}

/// Finds the first candidate name on `PATH` that runs `probe` successfully.
fn find_working(names: &[&str], probe: &[&str]) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for directory in std::env::split_paths(&path) {
        for name in names {
            let candidate = directory.join(name);
            if !candidate.is_file() {
                continue;
            }
            let ok = std::process::Command::new(&candidate)
                .args(probe)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map(|status| status.success())
                .unwrap_or(false);
            if ok {
                return Some(candidate);
            }
        }
    }
    None
}

/// A shell invocation for tests that only need "some command through a shell".
///
/// The same test gives both a `bash` line and a PowerShell line, and whichever shell exists is
/// used; `None` means neither exists and the test should skip. Bash is preferred so that the
/// same assertions run on Linux CI and on Windows machines with Git for Windows.
pub enum ShellInvocation {
    /// Point at a concrete `bash` and run a POSIX command line.
    Bash(&'static PathBuf, String),
    /// Use PowerShell by name and run a PowerShell command.
    PowerShell(String),
}

impl ShellInvocation {
    /// The request for this invocation.
    pub fn into_request(self) -> agent_hand::ExecRequest {
        use agent_hand::{ExecProgram, ExecRequest, Shell};
        match self {
            Self::Bash(bash, line) => ExecRequest::new(ExecProgram::ShellLine {
                shell: Shell::Custom(bash.display().to_string()),
                line,
            }),
            Self::PowerShell(line) => ExecRequest::new(ExecProgram::ShellLine {
                shell: Shell::PowerShell,
                line,
            }),
        }
    }
}

/// Picks a shell for the given `bash` and PowerShell command lines.
pub fn shell(bash_line: &str, powershell_line: &str) -> Option<ShellInvocation> {
    if let Some(bash) = working_bash() {
        return Some(ShellInvocation::Bash(bash, bash_line.to_owned()));
    }
    if working_powershell().is_some() {
        return Some(ShellInvocation::PowerShell(powershell_line.to_owned()));
    }
    None
}

/// A hand whose [`Shell::Auto`](agent_hand::Shell) resolves to a shell that works here.
///
/// Uses the explicit shell policy rather than the process's `PATH` order, so the test does not
/// depend on which `bash` a Windows machine happens to resolve first.
pub fn hand_with_working_shell(root: &TempRoot) -> Option<LocalHand> {
    if working_bash().is_some() {
        return Some(root.hand_with_shell(ShellChoice::Bash));
    }
    if working_powershell().is_some() {
        return Some(root.hand_with_shell(ShellChoice::PowerShell));
    }
    None
}

/// Runs `future` under a timeout that fails the test instead of hanging it.
pub async fn with_deadline<T>(
    label: &str,
    seconds: u64,
    future: impl std::future::Future<Output = T>,
) -> T {
    match tokio::time::timeout(std::time::Duration::from_secs(seconds), future).await {
        Ok(value) => value,
        Err(_) => panic!("{label} did not finish within {seconds}s"),
    }
}

/// Compiles only when the trait is in scope, which the exec tests need.
pub fn _trait_is_in_scope(hand: &dyn Hand) {
    let _ = hand.kind();
}
