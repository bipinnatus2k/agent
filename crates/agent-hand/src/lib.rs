//! The execution-environment seam for the agent runtime, plus its in-process adapters.
//!
//! A **Hand** is a disposable execution environment: it runs untrusted work (a shell command,
//! reading, writing or editing files) and can be destroyed at any time without harming the
//! Brain. The Brain is durable and owns state and decisions; it hands work to a Hand, and the
//! code that runs in the Hand never runs inside the Brain's process. See `GLOSSARY.md`.
//!
//! This crate is the seam ([`Hand`]) and the first adapters that implement it:
//!
//! - [`LocalHand`] runs directly on the local machine, with a root directory for file
//!   operations.
//! - [`FakeHand`] is a scripted, recording test double, so other crates can exercise Hand tools
//!   without touching a real process or file.
//!
//! Future adapters (a container, a remote host) implement the same trait. The request and
//! response types are `serde`-capable because they will cross a process boundary later.
//!
//! # Invariants
//!
//! 1. **File operations are confined.** Every [`Hand`] file operation resolves its path against
//!    the environment's root directory and refuses paths that escape it: after normalizing `.`
//!    and `..`, the result must be the root or below it. On Windows, drive letters, UNC paths and
//!    case-insensitive comparison are handled as far as the standard library and `dunce` allow.
//!    The check is lexical, so a symlink inside the root that points outside it is followed; it
//!    stops an agent from wandering out of its workspace by mistake, not an attacker who can
//!    already write to the root.
//! 2. **`exec` is not confined.** A command may run anywhere and do anything the process can. Only
//!    the runtime's permission rules (the Verdict) constrain it. The confinement above is a
//!    property of the *file* operations only, and the crate docs say so wherever it matters.
//! 3. **`exec` is bounded in time and kills its process tree.** When the caller drops the future,
//!    the [`CancellationToken`] fires, or the request's timeout expires, the process and
//!    everything it started are killed, and the future returns promptly with
//!    [`ExecStatus::Cancelled`] or [`ExecStatus::TimedOut`].
//! 4. **No `unsafe`.** Process-tree killing on Windows goes through a library (a job object), not
//!    hand-written Win32 code.
//!
//! # Read-only commands
//!
//! [`is_read_only_command_line`] is a convenience check the runtime can use to skip asking a
//! person about a harmless command. It is deliberately conservative, but it is **not a security
//! boundary**: never use it to grant a capability that a permission rule would otherwise refuse.
//!
//! [`CancellationToken`]: tokio_util::sync::CancellationToken

mod error;
mod exec;
mod fake;
mod file;
mod fsops;
mod hand;
mod local;
mod path;
mod readonly;

pub use crate::error::HandError;
pub use crate::exec::{CapturedOutput, ExecOutput, ExecProgram, ExecRequest, ExecStatus, Shell};
pub use crate::fake::{FakeCall, FakeHand, PendingReplies};
pub use crate::file::{
    DirEntry, DirListing, EditFileRequest, EditOutcome, EntryKind, FileContent, ImageContent,
    LineRange, ListDirRequest, ReadFileRequest, ReadImageRequest, WriteFileRequest, WriteOutcome,
    image_mime_type,
};
pub use crate::hand::{Hand, HandKind};
pub use crate::local::{LocalHand, ShellChoice};
pub use crate::readonly::{READ_ONLY_COMMANDS, is_read_only_command_line};
