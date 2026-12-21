//! Background archive maintenance: compression, retention pruning and blob garbage collection.
//!
//! `agent serve` spawns [`run`] once at startup. It runs [`Archive::maintain`] immediately and
//! then once per interval on a blocking worker thread, logging non-empty reports and errors.

use std::sync::Arc;
use std::time::{Duration, SystemTime};

use agent_archive::Archive;

/// Default interval between archive maintenance passes.
pub const DEFAULT_INTERVAL: Duration = Duration::from_secs(60 * 60);

/// Runs archive maintenance forever, on a blocking worker thread once per `interval`.
pub async fn run(
    archive: Arc<Archive>,
    compress_after: Duration,
    retention: Option<Duration>,
    interval: Duration,
) {
    let mut ticker = tokio::time::interval(interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        ticker.tick().await;
        let archive = Arc::clone(&archive);
        let result = tokio::task::spawn_blocking(move || {
            archive.maintain(SystemTime::now(), compress_after, retention)
        })
        .await;
        match result {
            Ok(Ok(report)) => {
                if report.compressed > 0 || report.pruned_logs > 0 || report.pruned_blobs > 0 {
                    tracing::info!(
                        compressed = report.compressed,
                        pruned_logs = report.pruned_logs,
                        pruned_blobs = report.pruned_blobs,
                        "archive maintenance pass finished"
                    );
                }
            }
            Ok(Err(error)) => tracing::warn!("archive maintenance failed: {error}"),
            Err(error) => tracing::warn!("archive maintenance task failed: {error}"),
        }
    }
}
