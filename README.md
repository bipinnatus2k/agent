# agent

An always-on AI agent runtime written in Rust, built on [Restate](https://restate.dev), a durable-execution engine. What makes it different: the agent decides for itself when to compact its context, a durable Brain is paired with disposable Hands, and every conversation is durable, with a transcript that is never lost.

<!-- Replace bipinnatus2k with your GitHub user or org if this repository is moved. -->
[![CI](https://github.com/bipinnatus2k/agent/actions/workflows/ci.yml/badge.svg)](https://github.com/bipinnatus2k/agent/actions/workflows/ci.yml)

## Status

Early and under active development — **not ready for use**. The design is written down in [GLOSSARY.md](GLOSSARY.md) and the ADRs under [docs/adr/](docs/adr/). Every crate has an implementation: the data model and compaction planning (`agent-core`), execution environments (`agent-hand`), the model seam and its `genai` adapter (`agent-model`), the plugin seam (`agent-plugin`), the built-in tools including image reading (`agent-tools`), the transcript archive with compression and retention (`agent-archive`), the Conversation object and never-waiting Step machine (`agent-restate`), and the configuration loader plus `agent` CLI (`agent-app`), including named agents, cron-scheduled Inputs and background archive maintenance.

Two paths have not been exercised against production infrastructure yet: the Restate integration tests have run against the embedded Restate server on Windows and run against a Docker testcontainer in CI on Ubuntu only, and the live `genai` network path has only been exercised against a local OpenAI-compatible mock, never against a real provider.

No license has been chosen yet. Until one is, you may read this repository, but **no permission to reuse, modify or distribute the code is granted**.

## Core ideas

- **Conversation** — the only durable unit in the runtime: one transcript, one context, one agent. An agent, and each Child it spawns, is a Conversation; the runtime has no other kind of durable object.
- **Run / Step** — a Conversation runs at most one Run at a time. A Run is a sequence of Steps: the model thinks once, then executes the tool calls it asked for.
- **Brain / Hand** — the Brain is the durable part that owns state and makes the decisions; a Hand is a disposable execution environment (shell, files, browser) that runs untrusted work and can be destroyed at any time without touching the Brain. The split is architectural only: a Hand never runs its own model loop ([ADR 0001](docs/adr/0001-brain-hand-architecture-split-only.md)).
- **Compaction and Handoff, initiated by the agent** — the runtime never auto-compacts. The agent calls Compaction as a Brain tool and says what to keep; the runtime turns that into a Checkpoint. A Handoff is a Checkpoint an agent writes when it judges a piece of work is done, for whoever picks it up next ([ADR 0004](docs/adr/0004-compaction-initiated-by-the-agent.md)).
- **Child / Parent and the Hypervisor** — each thing a Conversation wants to do in parallel is a Child; the Parent receives the Child's report as an Input. A Hypervisor is an agent trusted with the orchestration primitives: spawn, contact, stop, inspect. How to orchestrate is its decision, not the runtime's.
- **Attention / Answer** — when a conversation cannot proceed on its own, it raises an Attention (an approval or a question), one at a time. The human's reply — approve, reject, or free text — is an Answer.
- **Verdict and permission rules** — every action gets a Verdict: run automatically, ask a human first, or refuse. The most specific rule wins; Plugins can only tighten rules, never loosen them.
- **Plugins** — installable bundles of tools, prompt fragments, hooks and compaction strategies. A Conversation references a plugin by name.

## The never-waiting Step machine

A Conversation runs at most one Run at a time, and a Run is just a sequence of Steps.
Each Step is a single Restate invocation that does three things and returns: compact if the agent asked for it, let the model think once, dispatch the tool calls it requested.
Nothing in the runtime ever waits: tool results, Child reports, human Answers and timers all come back later as new Inputs, and each Input triggers the next Step.
Because no invocation outlives a Step, nothing depends on Restate's journal retention or on server timeouts ([ADR 0002](docs/adr/0002-conversation-single-durable-unit-never-waiting-step.md)).
The trade-off is accepted: a Steer takes effect only after the current batch of tool calls, and every Step pays one server round trip.

## Repository layout

A virtual-manifest Cargo workspace; every crate lives under `crates/`.

| Crate | Role | Status |
|---|---|---|
| `agent-core` | Pure logic: the Conversation model, transcript, Checkpoint/Compaction — no I/O | implemented |
| `agent-hand` | Execution environments (Hands): shell, files; a local adapter and a scripted test double | implemented |
| `agent-model` | The model seam and provider adapters (`genai`) | implemented; the live network path is exercised against a local mock only |
| `agent-plugin` | Plugin registry and traits | implemented |
| `agent-tools` | Built-in tools: `shell`, `read`, `write`, `edit`, and the Brain tools | implemented |
| `agent-archive` | Transcript archive: one append-only JSONL log per Conversation plus content-addressed blobs; zstd compression, retention pruning and blob GC | implemented |
| `agent-restate` | The Conversation object and the never-waiting Step machine on Restate | implemented; integration tests run in CI only |
| `agent-app` | Configuration (`agent.toml`) and the `agent` CLI | implemented |

## Development

Requirements: a recent stable Rust toolchain — the workspace uses edition 2024, so 1.85 or newer.

```sh
cargo build                 # build the workspace
cargo test                  # unit tests; tests that need Docker are skipped without it
cargo test --workspace --features restate-integration   # integration tests (needs Docker)
cargo clippy --workspace --all-targets -- -D warnings    # lints
cargo fmt --all -- --check  # formatting check (drop "-- --check" to format)
```

Integration tests need a Restate server. Two ways to provide one:

- **Docker (CI):** `restate-sdk-testcontainers` starts a real Restate server in a container. On a machine without Docker the tests are skipped cleanly — the tests are gated behind the `restate-integration` cargo feature, which plain `cargo test` does not enable. CI runs them on Ubuntu only (GitHub's Windows runners have no Docker).
- **Embedded server on Windows (local):** Restate's server crates are Unix-only upstream, so `tools/restate-lite-windows/` carries a patch for a Restate fork that makes the embeddable `restate-lite` build on Windows, plus a standalone `embed-server` crate that depends on that fork through Cargo. Build it from the `embed-server` directory (Cargo only reads `.cargo/config.toml` from the working directory upward), then point `AGENT_RESTATE_EMBED_SERVER` at the binary and the same integration tests run against the embedded server instead of Docker:

  ```sh
  cd tools/restate-lite-windows/embed-server
  cargo build
  cd ../../..
  AGENT_RESTATE_EMBED_SERVER='<path to agent-embed-server.exe>' cargo test -p agent-restate --features restate-integration
  ```

  The fork setup and prerequisites are described in [tools/restate-lite-windows/README.md](tools/restate-lite-windows/README.md).

## Configuration

`agent-app` reads `agent.toml` (missing keys fall back to built-in defaults; a missing file means all defaults). The intended default shape:

```toml
[restate]
url = "http://127.0.0.1:8080"

[models.main]
name = "deepseek/deepseek-chat"
api_key_env = "DEEPSEEK_API_KEY"

[agents.default]
model = "main"
root = "."
max_children = 8
max_steps = 200

[agents.chief]
model = "main"
max_children = 16

[shell]
program = "auto"

[permissions]
default = "ask"
"shell cargo *" = "auto"

[archive]
dir = "~/.agent/archive"
large_output_bytes = 65536
compress_after_days = 7
retention = "forever"

[[schedule]]
every = "0 9 * * 1-5"
to = "chief"
message = "morning report"
```

A Conversation whose key starts with a named agent's name (the text before the first `/`) uses
that `[agents.<name>]` profile; Children inherit their parent's profile because their key starts
with the parent's key, and other Conversations use `[agents.default]`. `[[schedule]]` entries are
five-field local-time cron expressions; while `agent serve` runs, each due entry is submitted as
a message to its `to` Conversation. Occurrences that pass while the process is down are skipped.
`agent serve` also runs archive maintenance hourly: idle logs older than `compress_after_days` are
compressed to `.jsonl.zst`, logs past `retention` are deleted, and blobs no remaining log
references are removed.

The CLI verbs (`agent --help`, `agent <verb> --help`):

| Verb | What it does |
|---|---|
| `agent serve` | Start the Restate endpoint that serves the runtime (default `127.0.0.1:9080`) |
| `agent send <conversation> <message...>` | Send a message to a conversation; `--steer` delivers it as a Steer for the active Run |
| `agent steer <conversation> <message...>` | Send a Steer to a Run in progress (takes effect after the current batch of tool calls) |
| `agent stop <conversation>` | Stop the current Run |
| `agent status <conversation>` | Show the status of a conversation |
| `agent events <conversation> [--from N] [--limit N] [--follow]` | Show a conversation's transcript entries |
| `agent asks` | List open Attentions |
| `agent answer <conversation> <attention-id> <answer...>` | Answer an open question or approval |
| `agent chat [conversation]` | Talk with a conversation interactively (default conversation `me`) |
| `agent version` | Print the version |

## More

- [GLOSSARY.md](GLOSSARY.md) — the vocabulary this project uses; the terms above are defined there.
- Architecture decisions under [docs/adr/](docs/adr/):
  - [ADR 0001 — between Brain and Hand there is only an architecture split](docs/adr/0001-brain-hand-architecture-split-only.md)
  - [ADR 0002 — Conversation is the only durable unit; the Step machine never waits](docs/adr/0002-conversation-single-durable-unit-never-waiting-step.md)
  - [ADR 0003 — the transcript is stored outside Restate and is append-only](docs/adr/0003-transcript-stored-outside-restate.md)
  - [ADR 0004 — Compaction is initiated by the agent](docs/adr/0004-compaction-initiated-by-the-agent.md)
