//! Minimal embedded Restate server for local integration tests on Windows.
//!
//! Starts the embedded single-node `restate-lite` server on random TCP ports, prints
//! `INGRESS=http://[::1]:<port>` and `ADMIN=http://[::1]:<port>` on stdout, and runs until stdin
//! is closed or Ctrl-C is pressed. `agent-restate`'s integration tests spawn this binary when
//! `AGENT_RESTATE_EMBED_SERVER` points at it.
//!
//! The URLs use the IPv6 loopback because the `[::]` listeners are IPv6-only on Windows.

use std::io::{Read, Write};

use restate_lite::{AddressKind, Options, Restate};

// The process-wide allocator. On Windows the static CRT lets mimalloc's `override` definitions
// replace the CRT's malloc/free and C++ new/delete, so RocksDB's native allocations use mimalloc
// as well (see .cargo/config.toml).
#[cfg(windows)]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[tokio::main(flavor = "multi_thread")]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .init();

    // Optional data-directory argument; without one the server uses a fresh directory under the
    // system temp directory.
    let data_dir = match std::env::args().nth(1) {
        Some(path) => Some(std::path::PathBuf::from(path)),
        None => {
            let dir =
                std::env::temp_dir().join(format!("agent-embed-server-{}", std::process::id()));
            std::fs::create_dir_all(&dir)?;
            Some(dir)
        }
    };
    let options = Options {
        data_dir,
        use_random_ports: true,
        enable_tcp: true,
        ..Default::default()
    };
    let restate = Restate::create(options).await?;
    let addresses = restate.get_bound_addresses();
    let port_of = |name: &str| -> Option<u16> {
        addresses.iter().find_map(|address| {
            if address.name == name && address.kind == AddressKind::Tcp {
                address.address.rsplit(':').next()?.parse().ok()
            } else {
                None
            }
        })
    };
    let ingress = port_of("http-ingress-server").expect("ingress bound");
    let admin = port_of("admin-api-server").expect("admin bound");
    println!("INGRESS=http://[::1]:{ingress}");
    println!("ADMIN=http://[::1]:{admin}");
    std::io::stdout().flush()?;

    let stdin_wait = tokio::task::spawn_blocking(|| {
        let mut buf = [0u8; 1];
        let _ = std::io::stdin().read(&mut buf);
    });
    tokio::select! {
        _ = stdin_wait => {}
        _ = tokio::signal::ctrl_c() => {}
    }
    restate.stop().await?;
    Ok(())
}
