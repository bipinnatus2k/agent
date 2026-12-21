//! Background delivery of `[[schedule]]` entries.
//!
//! When `agent serve` runs with at least one `[[schedule]]` configured, [`run`] loops: it finds
//! the earliest due time strictly after the current local time with
//! [`agent_restate::next_due`], sleeps until it, then submits every schedule due at that time as
//! an ordinary [`SubmitInput::Message`] to its target Conversation through the Restate ingress.
//!
//! Occurrences that fall while the process is not running are skipped; a run only ever fires the
//! next future occurrence of each schedule. Delivery failures are logged and do not stop the loop.

use agent_restate::{ConversationIngressClient, ScheduledInput, SubmitInput, next_due};
use chrono::{DateTime, Local};
use restate_sdk::ingress::ReqwestClient;
use restate_sdk::prelude::Json;

/// How long the scheduler waits before retrying after a delivery or connection error.
const RETRY_DELAY: std::time::Duration = std::time::Duration::from_secs(30);

/// Returns the entries in `schedules` whose next occurrence after `after` is exactly `due`.
pub fn due_at(
    schedules: &[ScheduledInput],
    after: DateTime<Local>,
    due: DateTime<Local>,
) -> Vec<&ScheduledInput> {
    schedules
        .iter()
        .filter(|schedule| schedule.cron.next_after(after) == Some(due))
        .collect()
}

/// Runs the schedule loop forever (or until there are no future occurrences).
pub async fn run(schedules: Vec<ScheduledInput>, ingress_url: String) {
    if schedules.is_empty() {
        return;
    }
    let client = match connect(&ingress_url) {
        Ok(client) => client,
        Err(error) => {
            tracing::error!("scheduler could not build the Restate client: {error}");
            return;
        }
    };
    loop {
        let now = Local::now();
        let Some(due) = next_due(&schedules, now) else {
            tracing::info!("scheduler has no future occurrences; stopping");
            return;
        };
        let wait = (due - now).to_std().unwrap_or_default();
        tokio::time::sleep(wait).await;
        // If the clock moved backwards or the sleep was shortened, wait until the due time.
        while Local::now() < due {
            let remaining = (due - Local::now()).to_std().unwrap_or_default();
            tokio::time::sleep(remaining).await;
        }
        for schedule in due_at(&schedules, now, due) {
            deliver(&client, schedule).await;
        }
    }
}

/// Builds an ingress client for `ingress_url`.
fn connect(ingress_url: &str) -> anyhow::Result<ReqwestClient> {
    let uri = ingress_url
        .parse()
        .map_err(|error| anyhow::anyhow!("invalid restate.url `{ingress_url}`: {error}"))?;
    ReqwestClient::connect(uri)
        .map_err(|error| anyhow::anyhow!("could not connect to Restate at {ingress_url}: {error}"))
}

/// Submits one scheduled message to its target Conversation.
async fn deliver(client: &ReqwestClient, schedule: &ScheduledInput) {
    let conversation = ConversationIngressClient::from_client(client.clone(), schedule.to.clone());
    let input = SubmitInput::Message {
        text: schedule.message.clone(),
        steer: false,
    };
    match conversation.submit(Json(input)).call().await {
        Ok(response) => {
            if let Err(error) = response.into_body() {
                tracing::warn!(
                    "scheduled input to `{}` returned an undecodable reply: {error}",
                    schedule.to
                );
            } else {
                tracing::info!(
                    "scheduled input `{}` delivered to `{}`",
                    schedule.cron.expression(),
                    schedule.to
                );
            }
        }
        Err(error) => {
            tracing::warn!("scheduled input to `{}` failed: {error}", schedule.to);
            tokio::time::sleep(RETRY_DELAY).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_restate::CronSchedule;
    use chrono::TimeZone;

    fn schedule(every: &str, to: &str, message: &str) -> ScheduledInput {
        ScheduledInput {
            cron: CronSchedule::parse(every).expect("valid cron"),
            to: to.to_owned(),
            message: message.to_owned(),
        }
    }

    #[test]
    fn due_at_selects_only_the_schedules_due_at_that_minute() {
        let schedules = vec![
            schedule("0 9 * * *", "me", "nine"),
            schedule("0 21 * * *", "me", "nine pm"),
            schedule("30 9 * * *", "other", "half past"),
        ];
        let after = Local
            .with_ymd_and_hms(2026, 1, 5, 8, 0, 0)
            .single()
            .unwrap();
        let due = Local
            .with_ymd_and_hms(2026, 1, 5, 9, 0, 0)
            .single()
            .unwrap();
        let selected = due_at(&schedules, after, due);
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].message, "nine");

        let due = Local
            .with_ymd_and_hms(2026, 1, 5, 9, 30, 0)
            .single()
            .unwrap();
        let selected = due_at(&schedules, after, due);
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].to, "other");

        let due = Local
            .with_ymd_and_hms(2026, 1, 5, 10, 0, 0)
            .single()
            .unwrap();
        assert!(due_at(&schedules, after, due).is_empty());
    }
}
