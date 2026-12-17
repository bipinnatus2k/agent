#!/usr/bin/env bash
# Builds the embedded Restate server (`embed-server.exe`) for local Windows integration tests.
#
# Restate's server crates are Unix-only upstream (they use Unix domain sockets unconditionally
# and publish no crates.io packages or Windows binaries). This script downloads the Restate
# v1.8.2 source and the pinned dependency forks, applies windows.patch, and builds the
# `embed-server` example of `restate-lite`.
#
# Prerequisites:
#   - Windows x64 with the MSVC build tools (cl.exe, link.exe)
#   - Rust 1.100.0 (Restate's rust-toolchain.toml)
#   - CMake (for librdkafka)
#   - protoc (set PROTOC to its full Windows path, or put it on PATH)
#   - libclang (set LIBCLANG_PATH to the LLVM bin directory; usually found on PATH)
#
# Usage:
#   bash tools/restate-lite-windows/prepare.sh [work-dir]
#
# The work directory defaults to target/restate-lite-windows. It receives:
#   restate/             the patched Restate v1.8.2 source
#   gitdeps/             the pinned dependency forks (RocksDB, snappy, librdkafka, raft, ...)
# and the binary ends up at restate/target/debug/examples/embed-server.exe.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORK="${1:-$REPO_ROOT/target/restate-lite-windows}"
mkdir -p "$WORK/gitdeps" "$WORK/downloads"

# Convert a POSIX path to a Windows path for native tools when cygpath is available.
to_win_path() {
    if command -v cygpath >/dev/null 2>&1; then
        cygpath -w "$1"
    else
        printf '%s' "$1"
    fi
}

fetch() {
    local name="$1" url="$2"
    local archive="$WORK/downloads/$name.tar.gz"
    if [ -s "$archive" ] && tar -tzf "$archive" >/dev/null 2>&1; then
        echo "using cached $archive"
        return
    fi
    echo "downloading $name ..."
    rm -f "$archive"
    curl -fsSL --retry 5 --retry-delay 3 -m 3600 -o "$archive" "$url"
    tar -tzf "$archive" >/dev/null
}

ROCKSDB_REV="30e863576e064900c5d9bb043db5b8bb5dc0011c"
SASL_REV="d3e87c54e87327ddbd226881d7546ab7696bf683"
RAFT_REV="9bab5c275ce25341f719c4f898bdca9577850a5d"
RDKAFKA_REV="e92cad90eff797a0dc29fa524cabb89b602ae234"
LIBRDKAFKA_REV="4de238f35b2af3c87391a1731c35bd868d7fedb6"
SNAPPY_REV="6af9287fbdb913f0794d0148c6aa43b58e63c8e3"
ROCKSDB_SUBMODULE_REV="3f56cbf410d680da46af16e6f19ab10da52be2f5"

# 1. Restate v1.8.2 source.
if [ ! -f "$WORK/restate/Cargo.toml" ]; then
    fetch restate-1.8.2 "https://codeload.github.com/restatedev/restate/tar.gz/refs/tags/v1.8.2"
    tar -xzf "$WORK/downloads/restate-1.8.2.tar.gz" -C "$WORK"
    mv "$WORK/restate-1.8.2" "$WORK/restate"
fi

cd "$WORK/gitdeps"

# 2. The pinned forks referenced by Restate's Cargo manifests.
fetch rust-rocksdb "https://codeload.github.com/restatedev/rust-rocksdb/tar.gz/$ROCKSDB_REV"
[ -d "rust-rocksdb-$ROCKSDB_REV" ] || tar -xzf "$WORK/downloads/rust-rocksdb.tar.gz" -C "$WORK/gitdeps"

fetch rust-sasl "https://codeload.github.com/restatedev/rust-sasl/tar.gz/$SASL_REV"
[ -d "rust-sasl-$SASL_REV" ] || tar -xzf "$WORK/downloads/rust-sasl.tar.gz" -C "$WORK/gitdeps"

fetch raft-rs "https://codeload.github.com/restatedev/raft-rs/tar.gz/$RAFT_REV"
[ -d "raft-rs-$RAFT_REV" ] || tar -xzf "$WORK/downloads/raft-rs.tar.gz" -C "$WORK/gitdeps"

fetch rust-rdkafka "https://codeload.github.com/restatedev/rust-rdkafka/tar.gz/$RDKAFKA_REV"
[ -d "rust-rdkafka-$RDKAFKA_REV" ] || tar -xzf "$WORK/downloads/rust-rdkafka.tar.gz" -C "$WORK/gitdeps"

# 3. Submodules of those forks (codeload tarballs do not include submodules).
fetch librdkafka "https://codeload.github.com/confluentinc/librdkafka/tar.gz/$LIBRDKAFKA_REV"
LIBRDKAFKA_DIR="rust-rdkafka-$RDKAFKA_REV/rdkafka-sys/librdkafka"
if [ ! -f "$LIBRDKAFKA_DIR/LICENSE" ]; then
    tar -xzf "$WORK/downloads/librdkafka.tar.gz" -C "$WORK/gitdeps"
    rm -rf "$LIBRDKAFKA_DIR"
    mv "librdkafka-$LIBRDKAFKA_REV" "$LIBRDKAFKA_DIR"
fi

fetch snappy "https://codeload.github.com/google/snappy/tar.gz/$SNAPPY_REV"
SNAPPY_DIR="rust-rocksdb-$ROCKSDB_REV/librocksdb-sys/snappy"
if [ ! -f "$SNAPPY_DIR/CMakeLists.txt" ]; then
    tar -xzf "$WORK/downloads/snappy.tar.gz" -C "$WORK/gitdeps"
    rm -rf "$SNAPPY_DIR"
    mv "snappy-$SNAPPY_REV" "$SNAPPY_DIR"
fi

fetch rocksdb "https://codeload.github.com/facebook/rocksdb/tar.gz/$ROCKSDB_SUBMODULE_REV"
ROCKSDB_DIR="rust-rocksdb-$ROCKSDB_REV/librocksdb-sys/rocksdb"
if [ ! -f "$ROCKSDB_DIR/util/coding.h" ]; then
    tar -xzf "$WORK/downloads/rocksdb.tar.gz" -C "$WORK/gitdeps"
    rm -rf "$ROCKSDB_DIR"
    mv "rocksdb-$ROCKSDB_SUBMODULE_REV" "$ROCKSDB_DIR"
fi

# 4. Apply the Windows port patch (idempotently).
cd "$WORK/restate"
if [ ! -f lite/examples/embed-server.rs ]; then
    git apply "$SCRIPT_DIR/windows.patch"
fi

# 5. Build the embedded-server example.
if [ -z "${PROTOC:-}" ]; then
    if command -v protoc >/dev/null 2>&1; then
        PROTOC="$(command -v protoc)"
    else
        echo "error: protoc not found; install the protobuf compiler or set PROTOC to its Windows path" >&2
        exit 1
    fi
fi
export PROTOC="$(to_win_path "$PROTOC")"
if [ -n "${LIBCLANG_PATH:-}" ]; then
    export LIBCLANG_PATH="$(to_win_path "$LIBCLANG_PATH")"
fi

cargo build -p restate-lite --example embed-server

EXE="$WORK/restate/target/debug/examples/embed-server.exe"
echo
echo "built: $EXE"
echo "run the integration tests against it with:"
echo "  AGENT_RESTATE_EMBED_SERVER=\"$(to_win_path "$EXE")\" cargo test -p agent-restate --features restate-integration"
