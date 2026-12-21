//! Five-field cron schedules used by `[[schedule]]` entries.
//!
//! A cron expression has five whitespace-separated fields: minute (`0-59`), hour (`0-23`),
//! day of month (`1-31`), month (`1-12`) and day of week (`0-6`, with `7` also accepted as
//! Sunday). Each field is a comma-separated list of items; an item is `*`, a number, a
//! `start-end` range or a step form (`*/n`, `start-end/n`, `start/n`), and `,` combines them.
//!
//! Times are local wall-clock times. When both the day-of-month and the day-of-week fields are
//! restricted (neither starts with `*`), a date matches when either field matches — the
//! traditional cron rule; otherwise both fields must match. The pure [`CronSchedule::next_after`]
//! and [`next_due`] functions are unit-tested without a clock; the scheduler loop uses them with
//! the current local time.

use chrono::{DateTime, Datelike, Days, Local, LocalResult, TimeZone};
use thiserror::Error;

/// An error raised while parsing a cron expression.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("invalid cron expression `{expression}`: {reason}")]
pub struct CronError {
    /// The rejected expression as written.
    expression: String,
    /// What was wrong with it.
    reason: String,
}

impl CronError {
    fn new(expression: &str, reason: impl Into<String>) -> Self {
        Self {
            expression: expression.to_owned(),
            reason: reason.into(),
        }
    }
}

/// A parsed five-field cron schedule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CronSchedule {
    /// The original expression text.
    expression: String,
    /// Allowed minutes, ascending.
    minutes: Vec<u8>,
    /// Allowed hours, ascending.
    hours: Vec<u8>,
    /// Bitmask of allowed days of month (bit `day`, 1-31).
    days_of_month: u64,
    /// Bitmask of allowed months (bit `month`, 1-12).
    months: u64,
    /// Bitmask of allowed days of week (bit `weekday`, 0 = Sunday through 6 = Saturday).
    days_of_week: u64,
    /// Whether the day-of-month field is restricted (does not start with `*`).
    day_of_month_restricted: bool,
    /// Whether the day-of-week field is restricted (does not start with `*`).
    day_of_week_restricted: bool,
}

impl CronSchedule {
    /// Parses a five-field cron expression.
    ///
    /// # Errors
    ///
    /// Returns [`CronError`] when the expression does not have exactly five fields, a field
    /// contains an invalid item, or a value is outside its field's range.
    pub fn parse(expression: &str) -> Result<Self, CronError> {
        let fields: Vec<&str> = expression.split_whitespace().collect();
        if fields.len() != 5 {
            return Err(CronError::new(
                expression,
                format!("expected 5 fields, found {}", fields.len()),
            ));
        }
        let minute_mask = parse_field(fields[0], 0, 59)
            .map_err(|reason| CronError::new(expression, format!("minute field: {reason}")))?;
        let hour_mask = parse_field(fields[1], 0, 23)
            .map_err(|reason| CronError::new(expression, format!("hour field: {reason}")))?;
        let day_of_month_mask = parse_field(fields[2], 1, 31).map_err(|reason| {
            CronError::new(expression, format!("day-of-month field: {reason}"))
        })?;
        let month_mask = parse_field(fields[3], 1, 12)
            .map_err(|reason| CronError::new(expression, format!("month field: {reason}")))?;
        let mut day_of_week_mask = parse_field(fields[4], 0, 7)
            .map_err(|reason| CronError::new(expression, format!("day-of-week field: {reason}")))?;
        // Both 0 and 7 mean Sunday.
        if day_of_week_mask & (1u64 << 7) != 0 {
            day_of_week_mask &= !(1u64 << 7);
            day_of_week_mask |= 1;
        }
        Ok(Self {
            expression: expression.to_owned(),
            minutes: values_in_mask(minute_mask, 0, 59),
            hours: values_in_mask(hour_mask, 0, 23),
            days_of_month: day_of_month_mask,
            months: month_mask,
            days_of_week: day_of_week_mask,
            day_of_month_restricted: !fields[2].starts_with('*'),
            day_of_week_restricted: !fields[4].starts_with('*'),
        })
    }

    /// Returns the original cron expression text.
    pub fn expression(&self) -> &str {
        &self.expression
    }

    /// Returns the first local date-time strictly after `after` that matches this schedule.
    ///
    /// Returns `None` when no matching minute exists within the next eight years (for example
    /// `0 0 31 2 *`, which can never match).
    pub fn next_after(&self, after: DateTime<Local>) -> Option<DateTime<Local>> {
        let start_date = after.date_naive();
        for offset in 0..=(366 * 8) {
            let date = start_date.checked_add_days(Days::new(offset))?;
            if self.months & (1u64 << date.month()) == 0 || !self.matches_day(date) {
                continue;
            }
            for &hour in &self.hours {
                for &minute in &self.minutes {
                    let Some(naive) = date.and_hms_opt(u32::from(hour), u32::from(minute), 0)
                    else {
                        continue;
                    };
                    let candidate = match Local.from_local_datetime(&naive) {
                        LocalResult::Single(value) => value,
                        LocalResult::Ambiguous(earliest, _) => earliest,
                        LocalResult::None => continue,
                    };
                    if candidate > after {
                        return Some(candidate);
                    }
                }
            }
        }
        None
    }

    /// Returns whether `date` matches the day-of-month and day-of-week fields.
    fn matches_day(&self, date: chrono::NaiveDate) -> bool {
        let day_of_month = self.days_of_month & (1u64 << date.day()) != 0;
        let day_of_week = self.days_of_week & (1u64 << date.weekday().num_days_from_sunday()) != 0;
        match (self.day_of_month_restricted, self.day_of_week_restricted) {
            (true, true) => day_of_month || day_of_week,
            (true, false) => day_of_month,
            (false, true) => day_of_week,
            (false, false) => true,
        }
    }
}

/// One `[[schedule]]` entry: when to fire, which Conversation receives the message, and the text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScheduledInput {
    /// The parsed cron schedule.
    pub cron: CronSchedule,
    /// Conversation key that receives the scheduled message.
    pub to: String,
    /// Message delivered as a `Message` Input.
    pub message: String,
}

/// Returns the earliest next firing time among `schedules` strictly after `after`.
pub fn next_due(schedules: &[ScheduledInput], after: DateTime<Local>) -> Option<DateTime<Local>> {
    schedules
        .iter()
        .filter_map(|schedule| schedule.cron.next_after(after))
        .min()
}

/// Parses one cron field into a bitmask of allowed values in `min..=max`.
fn parse_field(field: &str, min: u32, max: u32) -> Result<u64, String> {
    if field.is_empty() {
        return Err("field is empty".to_owned());
    }
    let mut mask = 0u64;
    for item in field.split(',') {
        if item.is_empty() {
            return Err(format!("empty list item in `{field}`"));
        }
        let (range_part, step_part) = match item.split_once('/') {
            Some((range, step)) => {
                if step.contains('/') {
                    return Err(format!("more than one step in `{item}`"));
                }
                (range, Some(step))
            }
            None => (item, None),
        };
        let step = match step_part {
            Some(step) => match step.parse::<u32>() {
                Ok(0) | Err(_) => return Err(format!("invalid step `{step}` in `{item}`")),
                Ok(step) => step,
            },
            None => 1,
        };
        let (start, end) = if range_part == "*" {
            (min, max)
        } else if let Some((start, end)) = range_part.split_once('-') {
            let start = parse_value(start, min, max)?;
            let end = parse_value(end, min, max)?;
            if start > end {
                return Err(format!("range `{range_part}` is reversed"));
            }
            (start, end)
        } else {
            let value = parse_value(range_part, min, max)?;
            if step_part.is_some() {
                (value, max)
            } else {
                (value, value)
            }
        };
        let mut value = start;
        while value <= end {
            mask |= 1u64 << value;
            value += step;
        }
    }
    Ok(mask)
}

/// Parses one number of a cron field and checks it is within `min..=max`.
fn parse_value(text: &str, min: u32, max: u32) -> Result<u32, String> {
    let value = text
        .parse::<u32>()
        .map_err(|_| format!("invalid number `{text}`"))?;
    if value < min || value > max {
        return Err(format!("value {value} is outside {min}-{max}"));
    }
    Ok(value)
}

/// Collects the values whose bit is set in `mask` within `min..=max`, ascending.
fn values_in_mask(mask: u64, min: u32, max: u32) -> Vec<u8> {
    (min..=max)
        .filter(|value| mask & (1u64 << value) != 0)
        .map(|value| value as u8)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn local(year: i32, month: u32, day: u32, hour: u32, minute: u32) -> DateTime<Local> {
        Local
            .with_ymd_and_hms(year, month, day, hour, minute, 0)
            .earliest()
            .expect("valid local time")
    }

    #[test]
    fn parses_wildcards_lists_ranges_and_steps() {
        let schedule = CronSchedule::parse("*/15 9-17 1,15 * 1-5").expect("valid cron");
        assert_eq!(
            schedule.minutes,
            vec![0, 15, 30, 45],
            "step over the whole range"
        );
        assert_eq!(schedule.hours, (9..=17).collect::<Vec<u8>>());
        assert!(schedule.days_of_month & (1 << 1) != 0);
        assert!(schedule.days_of_month & (1 << 15) != 0);
        assert!(schedule.days_of_month & (1 << 2) == 0);
        assert_eq!(schedule.months, (1u64 << 13) - 2, "all months 1-12");
        assert!(schedule.day_of_month_restricted);
        assert!(schedule.day_of_week_restricted);
        assert_eq!(schedule.expression(), "*/15 9-17 1,15 * 1-5");
    }

    #[test]
    fn sunday_can_be_written_as_0_or_7() {
        let zero = CronSchedule::parse("0 0 * * 0").expect("valid");
        let seven = CronSchedule::parse("0 0 * * 7").expect("valid");
        assert_eq!(zero.days_of_week, seven.days_of_week);
        assert_eq!(zero.days_of_week, 1);
    }

    #[test]
    fn step_from_a_start_reaches_the_end_of_the_range() {
        let schedule = CronSchedule::parse("5/20 * * * *").expect("valid");
        assert_eq!(schedule.minutes, vec![5, 25, 45]);
    }

    #[test]
    fn rejects_malformed_expressions() {
        for (expression, needle) in [
            ("* * * *", "expected 5 fields"),
            ("* * * * * *", "expected 5 fields"),
            ("60 * * * *", "minute field"),
            ("* 24 * * *", "hour field"),
            ("* * 0 * *", "day-of-month field"),
            ("* * 32 * *", "day-of-month field"),
            ("* * * 13 *", "month field"),
            ("* * * * 8", "day-of-week field"),
            ("*/0 * * * *", "invalid step"),
            ("5-1 * * * *", "reversed"),
            ("1,,2 * * * *", "empty list item"),
            ("a * * * *", "invalid number"),
        ] {
            let error = CronSchedule::parse(expression).expect_err(expression);
            assert!(
                error.to_string().contains(needle),
                "expression {expression:?}: {error}"
            );
        }
    }

    #[test]
    fn next_after_finds_the_next_matching_minute() {
        let schedule = CronSchedule::parse("*/15 9-17 * * 1-5").expect("valid");
        // 2026-12-21 is a Monday.
        let after = local(2026, 12, 21, 9, 7);
        assert_eq!(schedule.next_after(after), Some(local(2026, 12, 21, 9, 15)));
        let after = local(2026, 12, 21, 17, 45);
        // After the last slot on Monday comes 09:00 on Tuesday.
        assert_eq!(schedule.next_after(after), Some(local(2026, 12, 22, 9, 0)));
        // Saturday and Sunday have no slots; the next one is Monday 09:00.
        assert_eq!(
            schedule.next_after(local(2026, 12, 26, 12, 0)),
            Some(local(2026, 12, 28, 9, 0))
        );
    }

    #[test]
    fn next_after_is_strictly_after_the_given_time() {
        let schedule = CronSchedule::parse("* * * * *").expect("valid");
        assert_eq!(
            schedule.next_after(local(2026, 12, 21, 10, 30)),
            Some(local(2026, 12, 21, 10, 31))
        );
        let hourly = CronSchedule::parse("0 * * * *").expect("valid");
        assert_eq!(
            hourly.next_after(local(2026, 12, 21, 10, 0)),
            Some(local(2026, 12, 21, 11, 0))
        );
    }

    #[test]
    fn day_of_month_and_day_of_week_match_either_when_both_are_restricted() {
        // 2026-12-01 is a Tuesday.
        let schedule = CronSchedule::parse("0 0 1 * 1").expect("valid");
        assert_eq!(
            schedule.next_after(local(2026, 12, 1, 0, 0)),
            Some(local(2026, 12, 7, 0, 0)),
            "Monday the 7th matches the weekday"
        );
        let schedule = CronSchedule::parse("0 0 1 * *").expect("valid");
        assert_eq!(
            schedule.next_after(local(2026, 12, 1, 0, 0)),
            Some(local(2027, 1, 1, 0, 0)),
            "only the day of month is restricted"
        );
        let schedule = CronSchedule::parse("0 0 * * 1").expect("valid");
        assert_eq!(
            schedule.next_after(local(2026, 12, 1, 0, 0)),
            Some(local(2026, 12, 7, 0, 0)),
            "only the weekday is restricted"
        );
    }

    #[test]
    fn impossible_dates_have_no_next_occurrence() {
        let schedule = CronSchedule::parse("0 0 31 2 *").expect("valid shape");
        assert_eq!(schedule.next_after(local(2026, 12, 21, 0, 0)), None);
    }

    #[test]
    fn next_due_picks_the_earliest_schedule() {
        let schedules = vec![
            ScheduledInput {
                cron: CronSchedule::parse("0 12 * * *").expect("valid"),
                to: "noon".to_owned(),
                message: "lunch".to_owned(),
            },
            ScheduledInput {
                cron: CronSchedule::parse("30 9 * * *").expect("valid"),
                to: "morning".to_owned(),
                message: "coffee".to_owned(),
            },
        ];
        let due = next_due(&schedules, local(2026, 12, 21, 8, 0)).expect("due");
        assert_eq!(due, local(2026, 12, 21, 9, 30));
        assert_eq!(next_due(&[], local(2026, 12, 21, 8, 0)), None);
    }
}
