# restate-lite on Windows (local integration tests)

Upstream Restate's server crates are Unix-only: `restate-node`/`restate-lite` are not published on
crates.io (`publish = false`), official releases ship only macOS and Linux binaries, and the server
source imports `tokio::net::UnixListener`/`UnixStream` unconditionally. To run the embedded Restate
server on Windows the standard way — a Cargo git dependency on a fork — this directory contains:

- `windows.patch`: the source changes that make `restate-lite` build and run on Windows. It applies
  to Restate `v1.8.2`; the fork branch `windows-lite` at
  `https://github.com/bipinnatus2k/restate-windows-lite` carries the same changes.
- `embed-server/`: a tiny standalone crate (`agent-embed-server`) that depends on `restate-lite` from
  the fork and serves the embedded server `agent-restate`'s integration tests spawn.

## 1. Create the fork

The fork only has to exist in your own GitHub account; the branch name below (`windows-lite`) is what
`embed-server/Cargo.toml` expects.

```sh
# Fork restatedev/restate on GitHub to https://github.com/bipinnatus2k/restate-windows-lite first,
# then:
git clone https://github.com/bipinnatus2k/restate-windows-lite.git restate
cd restate
git remote add upstream https://github.com/restatedev/restate.git
git fetch upstream --tags
git switch -c windows-lite v1.8.2
git apply /path/to/agent/tools/restate-lite-windows/windows.patch
git add -A
git commit -m "Windows: make restate-lite build and run on Windows"
git push -u origin windows-lite
```

The fork is a normal clone of the Restate repository; nothing else needs to be committed by hand.
Cargo fetches the git dependencies and their submodules (RocksDB and snappy inside
`restatedev/rust-rocksdb`, librdkafka inside `restatedev/rust-rdkafka`) automatically when building
the dependency. If your fork lives at a different URL, update it in `embed-server/Cargo.toml`.

## 2. Build the embed server

Build the `embed-server` crate. It is its own workspace and is not part of the main agent workspace,
so ordinary `cargo build`/`cargo test` runs do not compile Restate at all.

Prerequisites: Rust 1.100 or newer (Restate's MSRV is 1.100.0), MSVC build tools, CMake, `protoc`
(put it on `PATH` or set `PROTOC` to its Windows path), and libclang (set `LIBCLANG_PATH` to the
LLVM `bin` directory, or have `libclang.dll` on `PATH`).

```sh
cd tools/restate-lite-windows/embed-server
cargo build
```

Run it from the `embed-server` directory: Cargo only reads `.cargo/config.toml` from the working
directory upward, and `embed-server/.cargo/config.toml` sets `--cfg tokio_unstable`, which the
Restate crates need (`tokio::task::Builder` is gated on it). Restate's own `.cargo/config.toml`
does not apply when Restate is consumed as a dependency.

On Windows the embed server also uses [mimalloc](https://github.com/microsoft/mimalloc) as the
process-wide allocator. The `mimalloc` crate supplies the Rust global allocator, and because the
binary links the MSVC C runtime statically (`+crt-static` in `.cargo/config.toml`), mimalloc's
static override replaces the CRT's `malloc`/`free` and C++ `new`/`delete` as well. That is what
makes RocksDB's native allocations use mimalloc. `libmimalloc-sys` does not define
`MI_MALLOC_OVERRIDE` on Windows itself, so `.cargo/config.toml` passes
`CXXFLAGS=-DMI_MALLOC_OVERRIDE` to the C/C++ compiler.

The first build compiles RocksDB and the rest of the Restate dependency tree and takes several
minutes. The binary is `tools/restate-lite-windows/embed-server/target/debug/agent-embed-server.exe`.

The fork's commit is pinned through the committed `embed-server/Cargo.lock`; replace
`branch = "windows-lite"` in `embed-server/Cargo.toml` with `rev = "<commit>"` to pin it in the
manifest instead.

## 3. Run the integration tests

```sh
AGENT_RESTATE_EMBED_SERVER='D:\Project\rust\agent\tools\restate-lite-windows\embed-server\target\debug\agent-embed-server.exe' \
  cargo test -p agent-restate --features restate-integration
```

With `AGENT_RESTATE_EMBED_SERVER` set, each test spawns its own `agent-embed-server.exe` with a
fresh data directory and random ports, serves the endpoint on a random loopback port and registers
it through the embedded server's admin API. Without the variable the tests use
`restate-sdk-testcontainers` (Docker), which is what CI runs on Linux.

`agent-embed-server` prints `INGRESS=http://[::1]:<port>` and `ADMIN=http://[::1]:<port>` and runs
until its stdin is closed or Ctrl-C is pressed. The URLs use the IPv6 loopback because the
`[::]` listeners are IPv6-only on Windows. It can also be started by hand:

```sh
tools/restate-lite-windows/embed-server/target/debug/agent-embed-server.exe C:\temp\restate-data
```

## What `windows.patch` changes

Source changes:

- `crates/types/src/net/listener.rs`: gate all Unix-domain-socket code behind `cfg(unix)`. On Windows
  only the TCP listener is bound, `ListenMode::Unix` alone is rejected, `try_accept` has a
  Windows-only TCP body, and `UnixStream` is aliased to `TcpStream` so the shared
  `Either<TcpStream, UnixStream>` signature still type-checks (the right variant is never built).
- `crates/types/src/net/selection.rs`: `dialable` returns `false` for Unix-socket addresses on
  non-Unix, and the `std::os::unix` import is gated.
- `crates/core/src/network/net_util.rs`, `crates/core/src/network/grpc/connector.rs`: dialing a
  Unix-socket peer address on non-Unix returns an `Unsupported` error (or a channel that fails
  every call) instead of using `UnixStream`.
- `crates/types/src/cluster_marker.rs`: skip the parent-directory `File::open` + `sync_all` after
  the cluster-marker rename on non-Unix; Windows refuses to open a directory as a file.
- `crates/types/build.rs`, `crates/service-protocol-v4/build.rs`: use `std::path::absolute`
  instead of `canonicalize` for proto include paths. On Windows `canonicalize` returns a `\\?\`
  verbatim path that `protoc` cannot open.
- `lite/src/lib.rs`: when `enable_tcp` is false, `restate-lite` picks `ListenMode::Tcp` on non-Unix
  instead of `ListenMode::Unix`. `discover_deployment` registers through the admin API over TCP
  when an admin TCP address is bound (mapping `0.0.0.0`/`[::]` to loopback), and falls back to the
  Unix socket only on Unix.

Build-feature changes:

- `crates/admin/Cargo.toml`: drop the optional `restate-web-ui` git dependency and the
  `serve-web-ui` default feature (the admin UI is not needed by the embedded server).
- `crates/ingress-kafka/Cargo.toml`: build `rdkafka` without the `ssl-vendored` feature so OpenSSL
  does not have to be compiled from source on Windows. Kafka is not used by the embedded server.
- `Cargo.toml`, `crates/rocksdb/Cargo.toml`: drop `jemalloc` from the workspace `rocksdb`
  dependency's features and enable `rocksdb/jemalloc` only under
  `cfg(not(target_env = "msvc"))`. `tikv-jemalloc-sys` cannot be built by Restate's vendored
  configure script on MSVC; Unix keeps the jemalloc no-dump cache allocator.

Notes on consuming the fork as a dependency:

- Restate's own `[patch.crates-io]` sections are ignored when the fork is a dependency. That means
  DataFusion resolves from crates.io at `56.0.0` instead of Restate's pinned branch-56 commit (which
  only adds a performance fix for huge IN-lists), and `restate-workspace-hack` resolves to the
  empty crates.io package. This is what the Windows build has been tested with.
- Restate's `.cargo/config.toml` (`--cfg tokio_unstable`, `--cfg uuid_unstable`,
  `--cfg zerocopy_inline_always`) does not apply to a dependency's build. Of those, only
  `tokio_unstable` is required by Restate's code (`tokio::task::Builder` in `restate-core`,
  `restate-service-client` and `restate-tracing-instrumentation`); `embed-server/.cargo/config.toml`
  sets it for the whole dependency graph. `uuid_unstable` and `zerocopy_inline_always` are
  optimizations the build does not need.
- The patch keeps Restate's license: the server stays under the Business Source License 1.1 (the
  Rust SDK is MIT). It is used here only for local testing.

## Why not an embedded in-process server instead of a subprocess?

`restate-lite` keeps process-global state (`RESTATE_RUNNING`, `TaskCenter`, the current config), so
several tests in one test binary cannot each start their own server in-process. Spawning one
`agent-embed-server.exe` per test keeps the tests isolated and lets them run in parallel.
