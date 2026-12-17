# Restate Lite on Windows (local integration tests)

Upstream Restate's server is Unix-only: the `restate-node` and `restate-lite` crates are not
published on crates.io (`publish = false`), the official releases ship only macOS and Linux
binaries (no Windows asset as of v1.8.2), and the server source imports `tokio::net::UnixListener`
and `UnixStream` unconditionally. This directory contains a patch that makes `restate-lite`
compile and run on Windows, plus a script that fetches the sources and builds the small
`embed-server` example used by `agent-restate`'s integration tests.

## What `windows.patch` changes

Source changes (Restate v1.8.2):

- `crates/types/src/net/listener.rs`: gate all Unix-domain-socket code behind `cfg(unix)`. On
  Windows only the TCP listener is bound; `ListenMode::Unix` alone is rejected with an error.
  `try_accept` has a Windows-only body that accepts TCP connections; `UnixStream` is aliased to
  `TcpStream` so the shared `Either<TcpStream, UnixStream>` return type still type-checks (the
  right variant is never produced).
- `crates/types/src/net/selection.rs`: `dialable` returns `false` for Unix-socket addresses on
  non-Unix platforms and the `std::os::unix` import is gated.
- `crates/core/src/network/net_util.rs`, `crates/core/src/network/grpc/connector.rs`: dialing a
  Unix-socket peer address on non-Unix returns an `Unsupported` error (or a channel that fails
  every call) instead of using `UnixStream`.
- `crates/types/src/cluster_marker.rs`: skip the parent-directory `File::open` + `sync_all`
  after the cluster-marker rename on non-Unix; Windows refuses to open a directory as a file.
- `crates/types/build.rs`, `crates/service-protocol-v4/build.rs`: use `std::path::absolute`
  instead of `canonicalize` for proto include paths. On Windows `canonicalize` returns a
  `\\?\` verbatim path that `protoc` cannot open.
- `lite/src/lib.rs`: when `enable_tcp` is false, `restate-lite` now picks `ListenMode::Tcp` on
  non-Unix instead of `ListenMode::Unix`. `discover_deployment` registers through the admin
  API over TCP when an admin TCP address is bound (mapping `0.0.0.0`/`[::]` to loopback), and
  falls back to the Unix socket only on Unix.
- `lite/examples/embed-server.rs` (new): starts the embedded single-node server on random TCP
  ports, prints `INGRESS=http://[::1]:<port>` and `ADMIN=http://[::1]:<port>`, and runs until
  stdin closes or Ctrl-C. The URLs use the IPv6 loopback because the `[::]` listener is
  IPv6-only on Windows.

Build/dependency changes for an offline-friendly Windows build:

- DataFusion dependencies come from crates.io `=56.0.0` instead of the pinned branch-56 git
  commit. The pinned commit only carries a fix for quadratic IN-list deduplication in planning;
  it is not needed for the integration tests.
- The pinned forks (`rust-rocksdb`, `rust-sasl`, `raft-rs`, `rust-rdkafka`) are referenced as
  path dependencies under `../gitdeps/` so no git fetch is needed at build time.
- `crates/admin/Cargo.toml`: the optional `restate-web-ui` git dependency and the
  `serve-web-ui` default feature are removed (the admin UI is not needed).
- `crates/ingress-kafka/Cargo.toml`: `rdkafka` is built without `ssl-vendored` so OpenSSL does
  not have to be built from source. Kafka is not used by the embedded test server.
- `workspace-hack/Cargo.toml`: emptied (it only unifies features across the workspace and
  pulled in unrelated dependencies such as librdkafka).

The patch does not change Restate's license: the server stays under the Business Source
License 1.1 (the Rust SDK is MIT). It is used here only for local testing.

## Usage

```sh
# Prerequisites: Rust 1.100.0, MSVC build tools, CMake, protoc (set PROTOC or put it on PATH),
# libclang (set LIBCLANG_PATH or have LLVM on PATH).
bash tools/restate-lite-windows/prepare.sh

# Then follow the printed command, for example:
AGENT_RESTATE_EMBED_SERVER='D:\...\target\restate-lite-windows\restate\target\debug\examples\embed-server.exe' \
  cargo test -p agent-restate --features restate-integration
```

`prepare.sh` downloads Restate v1.8.2 and the pinned dependency forks into
`target/restate-lite-windows/` (the first build takes several minutes; RocksDB is compiled from
source), applies `windows.patch`, and builds `embed-server.exe`. The first launch of the large
debug binary can take a while while Windows scans it.

With `AGENT_RESTATE_EMBED_SERVER` set, `agent-restate`'s integration tests spawn
`embed-server.exe` per test instead of starting a Docker testcontainer; without it they use
`restate-sdk-testcontainers` as before (that is what CI does on Linux).
