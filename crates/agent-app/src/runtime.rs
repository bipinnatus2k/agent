//! Mapping from `agent.toml` configuration to the Restate runtime, and pure CLI helpers.
//!
//! [`runtime_config`] turns a [`Config`] loaded from `agent.toml` into the
//! [`agent_restate::RuntimeConfig`] the runtime consumes. The function is pure: it performs no
//! I/O and opens no archive, so it can be unit-tested without a Restate server.
//!
//! # Mapping decisions
//!
//! * Every entry in `[models]` becomes an [`agent_restate::ModelConfig`] keyed by its table name;
//!   `base_url` is passed through when present. `agents.default.model` names the default model
//!   and must exist in `[models]`.
//! * `[permissions]` rules are mapped one-to-one onto `agent-core` rules; duplicate patterns and
//!   empty patterns are rejected by `agent-core`'s `RuleSet`.
//! * `shell.program` maps `auto`/`bash`/`powershell` onto `agent-hand`'s `ShellChoice`.
//! * `agents.default.vision` maps onto the model request limit `send_images`: only `never` turns
//!   images off.
//! * `archive.large_output_bytes` maps onto the runtime's tool-output policy threshold;
//!   `archive.compress_after_days` and `archive.retention` map onto the archive maintenance
//!   settings the `agent serve` background task reads.
//! * `[ask] timeout` and `on_timeout` map onto the runtime's attention timeout and the answer
//!   used when an `ask` tool Attention times out; `agents.default.hand_timeout_answer` maps onto
//!   the answer used when an approval for a Hand tool call times out.
//! * Every `[agents.<name>]` section becomes a named [`AgentProfile`] in
//!   [`RuntimeConfig::named_agents`]. A Conversation whose key starts with `<name>` (before the
//!   first `/`) uses that profile; Children inherit their parent's profile because their key
//!   starts with the parent's key; other Conversations use `[agents.default]`.
//! * `[[schedule]]` entries become [`ScheduledInput`]s with a parsed [`CronSchedule`]; an invalid
//!   cron expression is a mapping error.
//! * `agents.default.instructions` and `agents.<name>.instructions` name files; [`runtime_config`]
//!   stays pure and leaves the texts empty. The CLI reads the files with [`apply_instructions`]
//!   (or [`load_instructions`] for the default agent) and sets them on the returned configuration.
//! * `plugins` is left at the runtime default (`builtin`).
//!
//! # Pure helpers
//!
//! [`parse_answer`] turns the words a human typed into an [`AnswerValue`], and
//! [`format_entry`] renders one transcript [`Entry`] as a single readable line. Both are used by
//! the CLI and unit-tested here.

use std::path::PathBuf;
use std::time::Duration;

use agent_core::{AnswerValue, AttentionKind, Entry, EntryKind, PermissionRule, RuleSet, Verdict};
use agent_hand::ShellChoice;
use agent_model::Limits;
use agent_restate::{
    AgentProfile, AskRecord, CronSchedule, ModelConfig as RuntimeModelConfig, RuntimeConfig,
    ScheduledInput, TimeoutAnswer,
};

use crate::config::{
    AgentConfig, Config, ShellProgram, TimeoutAnswer as ConfigTimeoutAnswer,
    Verdict as ConfigVerdict, Vision,
};

/// Maximum number of characters of free text shown by [`format_entry`] and
/// [`format_ask_record`].
const MAX_TEXT_CHARS: usize = 120;

/// Maps a parsed `agent.toml` configuration onto the runtime's configuration.
///
/// The mapping is described in the module documentation. Fields the runtime does not consume
/// yet are left untouched or ignored.
///
/// # Errors
///
/// Returns an error when:
///
/// * the default model named by `agents.default.model` is not defined in `[models]`;
/// * a permission rule has an empty pattern;
/// * the permission rules contain a duplicate pattern;
/// * a `[[schedule]]` entry has an invalid cron expression.
pub fn runtime_config(cfg: &Config) -> anyhow::Result<RuntimeConfig> {
    let default_model = cfg.agents.default.model.as_str();
    if !cfg.models.contains_key(default_model) {
        let available: Vec<&str> = cfg.models.keys().map(String::as_str).collect();
        let available = if available.is_empty() {
            "none".to_owned()
        } else {
            available.join(", ")
        };
        anyhow::bail!(
            "default model `{default_model}` is not defined under [models] (available: {available})"
        );
    }

    let models = cfg
        .models
        .iter()
        .map(|(name, model)| {
            let mut mapped = RuntimeModelConfig::new(
                name.clone(),
                model.name.clone(),
                model.api_key_env.clone(),
            );
            if let Some(base_url) = &model.base_url {
                mapped = mapped.with_base_url(base_url.clone());
            }
            mapped
        })
        .collect();

    let rules = cfg
        .permissions
        .rules
        .iter()
        .map(|rule| {
            PermissionRule::new(rule.pattern.clone(), map_verdict(rule.verdict)).map_err(|error| {
                anyhow::anyhow!("permission rule `{}` is invalid: {error}", rule.pattern)
            })
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let permissions = RuleSet::new(rules, map_verdict(cfg.permissions.default))
        .map_err(|error| anyhow::anyhow!("permission rules are invalid: {error}"))?;

    let mut runtime = RuntimeConfig::new(
        PathBuf::from(&cfg.archive.dir),
        PathBuf::from(&cfg.agents.default.root),
    )
    .map_err(|error| anyhow::anyhow!("could not build the runtime configuration: {error}"))?;

    runtime.models = models;
    runtime.default_model = default_model.to_owned();
    runtime.permissions = permissions;
    runtime.readonly_commands = cfg.shell.readonly_commands.clone();
    runtime.shell = map_shell(cfg.shell.program);
    runtime.model_limits =
        Limits::new(None, None).with_send_images(cfg.agents.default.vision != Vision::Never);
    runtime.large_output_bytes =
        usize::try_from(cfg.archive.large_output_bytes).unwrap_or(usize::MAX);
    runtime.ask_timeout = cfg.ask.timeout.duration();
    runtime.ask_on_timeout = map_timeout_answer(cfg.ask.on_timeout);
    runtime.hand_timeout_answer = map_timeout_answer(cfg.agents.default.hand_timeout_answer);
    runtime.max_children = cfg.agents.default.max_children as usize;
    runtime.max_steps = cfg.agents.default.max_steps;
    runtime.max_hand_seconds = cfg.agents.default.max_hand_seconds;
    runtime.max_hand_calls_per_step = cfg.limits.max_hand_calls_per_step as usize;
    runtime.transient_retries = cfg.limits.transient_retries;
    runtime.archive_compress_after =
        Duration::from_secs(u64::from(cfg.archive.compress_after_days) * 24 * 60 * 60);
    runtime.archive_retention = cfg.archive.retention.duration();
    for (name, agent) in &cfg.agents.named {
        runtime
            .named_agents
            .insert(name.clone(), map_agent_profile(agent));
    }
    runtime.schedules = cfg
        .schedule
        .iter()
        .map(|schedule| {
            let cron = CronSchedule::parse(&schedule.every)
                .map_err(|error| anyhow::anyhow!("[[schedule]] to `{}`: {error}", schedule.to))?;
            Ok(ScheduledInput {
                cron,
                to: schedule.to.clone(),
                message: schedule.message.clone(),
            })
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    // `plugins` keeps the `RuntimeConfig::new` default: the built-in plugin only.

    Ok(runtime)
}

/// Maps one `[agents.<name>]` entry onto a runtime [`AgentProfile`].
///
/// `instructions` is left empty; the CLI fills it from the instructions file with
/// [`apply_instructions`].
fn map_agent_profile(agent: &AgentConfig) -> AgentProfile {
    AgentProfile {
        model: agent.model.clone(),
        instructions: None,
        root: PathBuf::from(&agent.root),
        max_children: agent.max_children as usize,
        max_steps: agent.max_steps,
        max_hand_seconds: agent.max_hand_seconds,
        hand_timeout_answer: map_timeout_answer(agent.hand_timeout_answer),
        send_images: agent.vision != Vision::Never,
    }
}

/// Reads an instructions file at `path`.
fn read_instructions_file(path: &str) -> anyhow::Result<String> {
    std::fs::read_to_string(path)
        .map_err(|error| anyhow::anyhow!("could not read the instructions file `{path}`: {error}"))
}

/// Reads the instructions file named by `agents.default.instructions`, if one is configured.
///
/// A relative path is resolved against the current working directory. A missing or unreadable
/// file is an error naming the path.
pub fn load_instructions(cfg: &Config) -> anyhow::Result<Option<String>> {
    let Some(path) = cfg.agents.default.instructions.as_deref() else {
        return Ok(None);
    };
    Ok(Some(read_instructions_file(path)?))
}

/// Loads the instructions files for the default agent and every named agent onto `runtime`.
///
/// Relative paths are resolved against the current working directory. A missing or unreadable
/// file is an error naming the path.
pub fn apply_instructions(runtime: &mut RuntimeConfig, cfg: &Config) -> anyhow::Result<()> {
    runtime.instructions = load_instructions(cfg)?;
    for (name, agent) in &cfg.agents.named {
        let Some(path) = agent.instructions.as_deref() else {
            continue;
        };
        if let Some(profile) = runtime.named_agents.get_mut(name) {
            profile.instructions = Some(read_instructions_file(path)?);
        }
    }
    Ok(())
}

/// Maps the configuration file's verdict onto `agent-core`'s verdict.
fn map_verdict(verdict: ConfigVerdict) -> Verdict {
    match verdict {
        ConfigVerdict::Auto => Verdict::Auto,
        ConfigVerdict::Ask => Verdict::Ask,
        ConfigVerdict::Deny => Verdict::Deny,
    }
}

/// Maps the configuration file's timeout answer onto the runtime's timeout answer.
fn map_timeout_answer(answer: ConfigTimeoutAnswer) -> TimeoutAnswer {
    match answer {
        ConfigTimeoutAnswer::Reject => TimeoutAnswer::Reject,
        ConfigTimeoutAnswer::Deny => TimeoutAnswer::Deny,
    }
}

/// Maps the configuration file's shell program onto `agent-hand`'s shell choice.
fn map_shell(program: ShellProgram) -> ShellChoice {
    match program {
        ShellProgram::Auto => ShellChoice::Auto,
        ShellProgram::Bash => ShellChoice::Bash,
        ShellProgram::Powershell => ShellChoice::PowerShell,
    }
}

/// Parses the words typed by a human into an [`AnswerValue`].
///
/// A single keyword (case-insensitive, surrounding whitespace ignored) answers an approval:
/// `allow`, `approve`, `approved` and `yes` become [`AnswerValue::Approved`]; `deny`, `reject`,
/// `rejected` and `no` become [`AnswerValue::Rejected`]. Anything else, including multiple words,
/// becomes [`AnswerValue::Text`] with the words joined by single spaces.
pub fn parse_answer(words: &[String]) -> AnswerValue {
    let joined = words.join(" ");
    match joined.trim().to_ascii_lowercase().as_str() {
        "allow" | "approve" | "approved" | "yes" => AnswerValue::Approved,
        "deny" | "reject" | "rejected" | "no" => AnswerValue::Rejected,
        _ => AnswerValue::Text(joined),
    }
}

/// Formats one transcript entry as a single readable line, truncated to keep long text short.
///
/// The line starts with the entry's sequence number in brackets and a label describing the
/// entry kind, for example `[3] user: fix the test`, `[4] assistant: done (calls: shell)` or
/// `[5] tool result shell (ok): output`. Newlines and runs of whitespace in free text are
/// collapsed to single spaces, and free text longer than [`MAX_TEXT_CHARS`] characters is cut
/// with a trailing `...`.
pub fn format_entry(entry: &Entry) -> String {
    let sequence = entry.meta().sequence();
    match entry.kind() {
        EntryKind::UserMessage { text } => labelled(sequence, "user", &field(text)),
        EntryKind::AssistantMessage {
            text, tool_calls, ..
        } => {
            let text = field(text);
            let calls = tool_calls
                .iter()
                .map(|call| call.name())
                .collect::<Vec<_>>()
                .join(", ");
            let body = match (text.is_empty(), calls.is_empty()) {
                (true, true) => String::new(),
                (true, false) => format!("(calls: {calls})"),
                (false, true) => text,
                (false, false) => format!("{text} (calls: {calls})"),
            };
            labelled(sequence, "assistant", &body)
        }
        EntryKind::ToolResult {
            tool_name,
            output,
            failed,
            ..
        } => {
            let status = if *failed { "failed" } else { "ok" };
            let label = format!("tool result {tool_name} ({status})");
            labelled(sequence, &label, &field(output.visible_text()))
        }
        EntryKind::Checkpoint { summary, .. } => labelled(sequence, "checkpoint", &field(summary)),
        EntryKind::Handoff { summary, .. } => labelled(sequence, "handoff", &field(summary)),
        EntryKind::Attention { id, prompt, kind } => {
            let label = format!("attention {id} ({})", attention_kind_label(*kind));
            labelled(sequence, &label, &field(prompt))
        }
        EntryKind::Answer {
            attention_id,
            answer,
        } => {
            let label = format!("answer {attention_id}");
            labelled(sequence, &label, &answer_label(answer))
        }
        EntryKind::ChildSpawned { child_id, request } => {
            let label = format!("child spawned {child_id}");
            labelled(sequence, &label, &field(request))
        }
        EntryKind::ChildReported { child_id, report } => {
            let label = format!("child reported {child_id}");
            labelled(sequence, &label, &field(report))
        }
        EntryKind::SystemNote { text } => labelled(sequence, "system", &field(text)),
        EntryKind::Unknown => format!("[{sequence}] unknown entry"),
    }
}

/// Formats one open attention record from the `Asks` object as a single line.
pub fn format_ask_record(record: &AskRecord) -> String {
    format!(
        "conversation={} attention={} kind={} prompt={}",
        record.conversation,
        record.attention_id,
        attention_kind_label(record.kind),
        field(&record.prompt)
    )
}

/// Returns the human label of an attention kind.
fn attention_kind_label(kind: AttentionKind) -> &'static str {
    match kind {
        AttentionKind::Question => "question",
        AttentionKind::Approval => "approval",
    }
}

/// Returns the human label of an answer value.
fn answer_label(answer: &AnswerValue) -> String {
    match answer {
        AnswerValue::Approved => "approved".to_owned(),
        AnswerValue::Rejected => "rejected".to_owned(),
        AnswerValue::Text(text) => field(text),
    }
}

/// Formats `[sequence] label` or `[sequence] label: body` when the body is not empty.
fn labelled(sequence: u64, label: &str, body: &str) -> String {
    if body.is_empty() {
        format!("[{sequence}] {label}")
    } else {
        format!("[{sequence}] {label}: {body}")
    }
}

/// Collapses whitespace to single spaces and truncates to [`MAX_TEXT_CHARS`] characters.
fn field(text: &str) -> String {
    let one_line = collapse_whitespace(text);
    truncate_chars(&one_line, MAX_TEXT_CHARS)
}

/// Collapses every run of whitespace into one space and trims the ends.
fn collapse_whitespace(text: &str) -> String {
    let mut out = String::new();
    let mut pending_space = false;
    for character in text.chars() {
        if character.is_whitespace() {
            if !out.is_empty() {
                pending_space = true;
            }
        } else {
            if pending_space {
                out.push(' ');
                pending_space = false;
            }
            out.push(character);
        }
    }
    out
}

/// Truncates `text` to at most `max` characters, appending `...` when it is cut.
fn truncate_chars(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_owned();
    }
    let keep = max.saturating_sub(3);
    let mut out: String = text.chars().take(keep).collect();
    out.push_str("...");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::{
        ConversationId, EntryId, EntryMeta, OutputRef, RunId, ToolCall, ToolCallId, ToolOutput,
    };

    fn parsed(text: &str) -> Config {
        Config::from_toml(text).expect("configuration should be valid")
    }

    fn entry(sequence: u64, kind: EntryKind) -> Entry {
        let meta = EntryMeta::new(
            EntryId::new(format!("e{sequence}")).expect("entry id"),
            None,
            RunId::new("r0").expect("run id"),
            sequence,
        );
        Entry::new(meta, kind)
    }

    fn words(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_owned()).collect()
    }

    #[test]
    fn runtime_config_maps_every_supported_field() {
        let config = parsed(
            r#"
[restate]
url = "http://example.com:9090"

[models.main]
name = "deepseek/deepseek-chat"
api_key_env = "DEEPSEEK_API_KEY"
base_url = "https://api.example.com/v1"

[models.fast]
name = "openai/gpt-4o-mini"
api_key_env = "OPENAI_API_KEY"

[agents.default]
model = "main"
root = "work"
max_children = 4
max_steps = 50
max_hand_seconds = 120
hand_timeout_answer = "deny"
vision = "never"

[shell]
program = "bash"
readonly_commands = ["ls", "pwd"]

[permissions]
default = "deny"
"shell cargo *" = "auto"
"read .ssh/**" = "deny"
"shell rm *" = "ask"

[archive]
dir = "/var/archive"
large_output_bytes = 4096

[ask]
timeout = "30m"
on_timeout = "deny"

[limits]
max_hand_calls_per_step = 2
transient_retries = 0
"#,
        );

        let runtime = runtime_config(&config).expect("mapping should succeed");

        assert_eq!(runtime.models.len(), 2);
        let main = runtime.model_config("main").expect("main model");
        assert_eq!(main.name, "main");
        assert_eq!(main.model_name, "deepseek/deepseek-chat");
        assert_eq!(main.api_key_env, "DEEPSEEK_API_KEY");
        assert_eq!(main.base_url.as_deref(), Some("https://api.example.com/v1"));
        let fast = runtime.model_config("fast").expect("fast model");
        assert_eq!(fast.name, "fast");
        assert_eq!(fast.model_name, "openai/gpt-4o-mini");
        assert_eq!(fast.api_key_env, "OPENAI_API_KEY");
        assert_eq!(fast.base_url, None);

        assert_eq!(runtime.default_model, "main");
        assert_eq!(runtime.archive_dir, PathBuf::from("/var/archive"));
        assert_eq!(runtime.default_root, PathBuf::from("work"));

        assert_eq!(runtime.permissions.default_verdict(), Verdict::Deny);
        let rules = runtime
            .permissions
            .rules()
            .iter()
            .map(|rule| (rule.pattern(), rule.verdict()))
            .collect::<Vec<_>>();
        assert_eq!(
            rules,
            vec![
                ("shell cargo *", Verdict::Auto),
                ("shell git push*", Verdict::Ask),
                ("read .ssh/**", Verdict::Deny),
                ("shell rm *", Verdict::Ask),
            ]
        );

        assert_eq!(runtime.readonly_commands, vec!["ls", "pwd"]);
        assert_eq!(runtime.shell, ShellChoice::Bash);
        assert_eq!(runtime.plugins, vec!["builtin".to_owned()]);
        assert!(!runtime.model_limits.send_images());
        assert_eq!(runtime.model_limits.max_output_tokens(), None);
        assert_eq!(runtime.model_limits.temperature(), None);
        assert_eq!(runtime.large_output_bytes, 4096);
        assert_eq!(runtime.tool_output_policy().large_output_threshold(), 4096);
        assert_eq!(runtime.instructions, None);
        assert_eq!(
            runtime.ask_timeout,
            Some(std::time::Duration::from_secs(1800))
        );
        assert_eq!(runtime.ask_on_timeout, TimeoutAnswer::Deny);
        assert_eq!(runtime.hand_timeout_answer, TimeoutAnswer::Deny);
        assert_eq!(runtime.max_children, 4);
        assert_eq!(runtime.max_steps, 50);
        assert_eq!(runtime.max_hand_seconds, 120);
        assert_eq!(runtime.max_hand_calls_per_step, 2);
        assert_eq!(runtime.transient_retries, 0);
    }

    #[test]
    fn runtime_config_uses_defaults_for_an_empty_file() {
        let config = Config::from_toml("").expect("empty file");
        let runtime = runtime_config(&config).expect("mapping should succeed");

        assert_eq!(runtime.models.len(), 1);
        let main = runtime.model_config("main").expect("main model");
        assert_eq!(main.model_name, "deepseek/deepseek-chat");
        assert_eq!(main.api_key_env, "DEEPSEEK_API_KEY");
        assert_eq!(main.base_url, None);
        assert_eq!(runtime.default_model, "main");
        assert_eq!(runtime.default_root, PathBuf::from("."));
        assert_eq!(
            runtime.archive_dir,
            PathBuf::from(&config.archive.dir),
            "the archive directory comes from the expanded configuration value"
        );
        assert_eq!(runtime.permissions.default_verdict(), Verdict::Ask);
        assert_eq!(runtime.permissions.rules().len(), 3);
        assert_eq!(runtime.shell, ShellChoice::Auto);
        assert!(runtime.model_limits.send_images());
        assert_eq!(runtime.large_output_bytes, 65_536);
        assert_eq!(runtime.instructions, None);
        assert_eq!(runtime.ask_timeout, None);
        assert_eq!(runtime.ask_on_timeout, TimeoutAnswer::Reject);
        assert_eq!(runtime.hand_timeout_answer, TimeoutAnswer::Reject);
        assert_eq!(runtime.max_children, 8);
        assert_eq!(runtime.max_steps, 200);
        assert_eq!(runtime.max_hand_seconds, 600);
        assert_eq!(runtime.max_hand_calls_per_step, 8);
        assert_eq!(runtime.transient_retries, 5);
        assert_eq!(runtime.plugins, vec!["builtin".to_owned()]);
        assert!(runtime.named_agents.is_empty());
        assert!(runtime.schedules.is_empty());
    }

    #[test]
    fn runtime_config_maps_archive_maintenance_settings() {
        let defaults = runtime_config(&Config::from_toml("").expect("defaults"))
            .expect("mapping should succeed");
        assert_eq!(
            defaults.archive_compress_after,
            Duration::from_secs(7 * 24 * 60 * 60)
        );
        assert_eq!(defaults.archive_retention, None);

        let config = parsed("[archive]\ncompress_after_days = 3\nretention = \"5 days\"\n");
        let runtime = runtime_config(&config).expect("mapping should succeed");
        assert_eq!(
            runtime.archive_compress_after,
            Duration::from_secs(3 * 24 * 60 * 60)
        );
        assert_eq!(
            runtime.archive_retention,
            Some(Duration::from_secs(5 * 24 * 60 * 60))
        );
    }

    #[test]
    fn runtime_config_maps_named_agents_and_schedules() {
        let config = parsed(
            r#"
[models.main]
name = "deepseek/deepseek-chat"
api_key_env = "DEEPSEEK_API_KEY"

[models.fast]
name = "openai/gpt-4o-mini"
api_key_env = "OPENAI_API_KEY"

[agents.default]
model = "main"
max_steps = 50
hand_timeout_answer = "deny"

[agents.chief]
model = "fast"
root = "chief-work"
max_children = 2
max_steps = 30
max_hand_seconds = 90
hand_timeout_answer = "reject"
vision = "never"

[[schedule]]
every = "0 9 * * 1-5"
to = "chief"
message = "morning report"

[[schedule]]
every = "*/15 * * * *"
to = "me"
message = "ping"
"#,
        );

        let runtime = runtime_config(&config).expect("mapping should succeed");

        assert_eq!(runtime.named_agents.len(), 1);
        let chief = runtime
            .named_agents
            .get("chief")
            .expect("chief profile is mapped");
        assert_eq!(chief.model, "fast");
        assert_eq!(chief.instructions, None);
        assert_eq!(chief.root, PathBuf::from("chief-work"));
        assert_eq!(chief.max_children, 2);
        assert_eq!(chief.max_steps, 30);
        assert_eq!(chief.max_hand_seconds, 90);
        assert_eq!(chief.hand_timeout_answer, TimeoutAnswer::Reject);
        assert!(!chief.send_images);

        let profile = runtime.agent_profile("chief/scout");
        assert_eq!(profile.model, "fast");
        assert_eq!(profile.max_steps, 30);
        let default_profile = runtime.agent_profile("me");
        assert_eq!(default_profile.model, "main");
        assert_eq!(default_profile.max_steps, 50);
        assert_eq!(default_profile.hand_timeout_answer, TimeoutAnswer::Deny);
        assert!(default_profile.send_images);

        assert_eq!(runtime.schedules.len(), 2);
        assert_eq!(runtime.schedules[0].cron.expression(), "0 9 * * 1-5");
        assert_eq!(runtime.schedules[0].to, "chief");
        assert_eq!(runtime.schedules[0].message, "morning report");
        assert_eq!(runtime.schedules[1].cron.expression(), "*/15 * * * *");
        assert_eq!(runtime.schedules[1].to, "me");
        assert_eq!(runtime.schedules[1].message, "ping");
    }

    #[test]
    fn runtime_config_rejects_an_invalid_schedule_cron_expression() {
        let config = parsed(
            r#"
[[schedule]]
every = "61 * * * *"
to = "chief"
message = "morning report"
"#,
        );
        let error = runtime_config(&config).expect_err("invalid cron must be rejected");
        let message = error.to_string();
        assert!(message.contains("61 * * * *"), "{message}");
        assert!(message.contains("minute field"), "{message}");
        assert!(message.contains("chief"), "{message}");
    }

    #[test]
    fn runtime_config_maps_shell_programs_and_vision() {
        for (program, expected) in [
            ("auto", ShellChoice::Auto),
            ("bash", ShellChoice::Bash),
            ("powershell", ShellChoice::PowerShell),
        ] {
            let config = parsed(&format!("[shell]\nprogram = \"{program}\"\n"));
            let runtime = runtime_config(&config).expect("mapping should succeed");
            assert_eq!(runtime.shell, expected);
        }

        for (vision, expected) in [("auto", true), ("always", true), ("never", false)] {
            let config = parsed(&format!("[agents.default]\nvision = \"{vision}\"\n"));
            let runtime = runtime_config(&config).expect("mapping should succeed");
            assert_eq!(runtime.model_limits.send_images(), expected, "{vision}");
        }
    }

    #[test]
    fn runtime_config_rejects_a_missing_default_model() {
        let mut config = Config::from_toml("").expect("defaults");
        config.agents.default.model = "missing".to_owned();

        let error = runtime_config(&config).expect_err("missing model must be rejected");
        let message = error.to_string();
        assert!(message.contains("missing"), "{message}");
        assert!(message.contains("main"), "{message}");
    }

    #[test]
    fn runtime_config_rejects_duplicate_permission_patterns() {
        let mut config = Config::from_toml("").expect("defaults");
        config
            .permissions
            .rules
            .push(config.permissions.rules[0].clone());

        let error = runtime_config(&config).expect_err("duplicate patterns must be rejected");
        let message = error.to_string();
        assert!(message.contains("duplicate rule pattern"), "{message}");
        assert!(message.contains("shell cargo *"), "{message}");
    }

    #[test]
    fn runtime_config_rejects_an_empty_permission_pattern() {
        let mut config = Config::from_toml("").expect("defaults");
        config
            .permissions
            .rules
            .push(crate::config::PermissionRule {
                pattern: String::new(),
                verdict: crate::config::Verdict::Auto,
            });

        let error = runtime_config(&config).expect_err("empty patterns must be rejected");
        assert!(error.to_string().contains("cannot be empty"), "{error}");
    }

    #[test]
    fn load_instructions_reads_the_configured_file_or_reports_its_path() {
        let defaults = Config::from_toml("").expect("defaults");
        assert_eq!(
            load_instructions(&defaults).expect("no file configured"),
            None
        );

        let dir =
            std::env::temp_dir().join(format!("agent-app-instructions-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("agent.md");
        std::fs::write(&path, "Be brief.\n").expect("write instructions");
        let config = parsed(&format!(
            "[agents.default]\ninstructions = {:?}\n",
            path.to_string_lossy().replace('\\', "/")
        ));
        assert_eq!(
            load_instructions(&config).expect("instructions load"),
            Some("Be brief.\n".to_owned())
        );
        let _ = std::fs::remove_dir_all(&dir);

        let missing =
            parsed("[agents.default]\ninstructions = \"/no/such/agent-instructions.md\"\n");
        let error = load_instructions(&missing).expect_err("missing file must be an error");
        assert!(
            error.to_string().contains("/no/such/agent-instructions.md"),
            "{error}"
        );
    }

    #[test]
    fn apply_instructions_loads_default_and_named_agent_files() {
        let dir = std::env::temp_dir().join(format!(
            "agent-app-apply-instructions-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let default_path = dir.join("default.md");
        let chief_path = dir.join("chief.md");
        std::fs::write(&default_path, "DEFAULT-INSTRUCTIONS").expect("write default");
        std::fs::write(&chief_path, "CHIEF-INSTRUCTIONS").expect("write chief");
        let config = parsed(&format!(
            "[agents.default]\ninstructions = {:?}\n\n[agents.chief]\ninstructions = {:?}\n\n[agents.scout]\nmax_children = 2\n",
            default_path.to_string_lossy().replace('\\', "/"),
            chief_path.to_string_lossy().replace('\\', "/")
        ));

        let mut runtime = runtime_config(&config).expect("mapping should succeed");
        apply_instructions(&mut runtime, &config).expect("instructions load");

        assert_eq!(
            runtime.instructions.as_deref(),
            Some("DEFAULT-INSTRUCTIONS")
        );
        assert_eq!(
            runtime.named_agents["chief"].instructions.as_deref(),
            Some("CHIEF-INSTRUCTIONS")
        );
        assert_eq!(
            runtime.named_agents["scout"].instructions.as_deref(),
            Some("DEFAULT-INSTRUCTIONS"),
            "a named agent without its own instructions inherits the default file"
        );
        let _ = std::fs::remove_dir_all(&dir);

        let missing = parsed("[agents.chief]\ninstructions = \"/no/such/chief.md\"\n");
        let mut runtime = runtime_config(&missing).expect("mapping should succeed");
        let error = apply_instructions(&mut runtime, &missing)
            .expect_err("missing named instructions must be an error");
        assert!(error.to_string().contains("/no/such/chief.md"), "{error}");
    }

    #[test]
    fn parse_answer_maps_keywords_case_insensitively() {
        for word in ["allow", "approve", "approved", "yes", "YES", " Allow "] {
            assert_eq!(
                parse_answer(&words(&[word])),
                AnswerValue::Approved,
                "{word}"
            );
        }
        for word in ["deny", "reject", "rejected", "no", "NO", " deny "] {
            assert_eq!(
                parse_answer(&words(&[word])),
                AnswerValue::Rejected,
                "{word}"
            );
        }
    }

    #[test]
    fn parse_answer_falls_back_to_joined_text() {
        assert_eq!(
            parse_answer(&words(&["blue"])),
            AnswerValue::Text("blue".to_owned())
        );
        assert_eq!(
            parse_answer(&words(&["blue", "green"])),
            AnswerValue::Text("blue green".to_owned())
        );
        assert_eq!(
            parse_answer(&words(&["allow", "extra"])),
            AnswerValue::Text("allow extra".to_owned())
        );
        assert_eq!(parse_answer(&[]), AnswerValue::Text(String::new()));
    }

    #[test]
    fn format_entry_renders_user_and_assistant_messages() {
        assert_eq!(
            format_entry(&entry(
                3,
                EntryKind::UserMessage {
                    text: "fix the test".to_owned()
                }
            )),
            "[3] user: fix the test"
        );
        assert_eq!(
            format_entry(&entry(
                4,
                EntryKind::AssistantMessage {
                    text: "done".to_owned(),
                    reasoning: None,
                    tool_calls: vec![
                        ToolCall::new(ToolCallId::new("c1").expect("call id"), "shell", "{}"),
                        ToolCall::new(ToolCallId::new("c2").expect("call id"), "read", "{}"),
                    ],
                }
            )),
            "[4] assistant: done (calls: shell, read)"
        );
        assert_eq!(
            format_entry(&entry(
                5,
                EntryKind::AssistantMessage {
                    text: String::new(),
                    reasoning: None,
                    tool_calls: vec![ToolCall::new(
                        ToolCallId::new("c1").expect("call id"),
                        "shell",
                        "{}"
                    )],
                }
            )),
            "[5] assistant: (calls: shell)"
        );
        assert_eq!(
            format_entry(&entry(
                6,
                EntryKind::AssistantMessage {
                    text: String::new(),
                    reasoning: None,
                    tool_calls: Vec::new(),
                }
            )),
            "[6] assistant"
        );
    }

    #[test]
    fn format_entry_truncates_and_flattens_long_text() {
        let long = format!("first line\nsecond line {}", "x".repeat(300));
        let line = format_entry(&entry(7, EntryKind::UserMessage { text: long }));

        assert!(!line.contains('\n'), "{line}");
        assert!(line.ends_with("..."), "{line}");
        assert!(
            line.starts_with("[7] user: first line second line "),
            "{line}"
        );
        let text = line.trim_start_matches("[7] user: ");
        assert_eq!(text.chars().count(), MAX_TEXT_CHARS);
    }

    #[test]
    fn format_entry_renders_tool_results_ok_and_failed() {
        assert_eq!(
            format_entry(&entry(
                5,
                EntryKind::ToolResult {
                    call_id: ToolCallId::new("c1").expect("call id"),
                    tool_name: "shell".to_owned(),
                    output: ToolOutput::Inline {
                        text: "hello\nworld".to_owned()
                    },
                    failed: false,
                }
            )),
            "[5] tool result shell (ok): hello world"
        );
        assert_eq!(
            format_entry(&entry(
                6,
                EntryKind::ToolResult {
                    call_id: ToolCallId::new("c2").expect("call id"),
                    tool_name: "write".to_owned(),
                    output: ToolOutput::External {
                        preview: "large output preview".to_owned(),
                        reference: OutputRef::new("sha256:abc").expect("reference"),
                        original_bytes: 10_000,
                    },
                    failed: true,
                }
            )),
            "[6] tool result write (failed): large output preview"
        );
    }

    #[test]
    fn format_entry_renders_checkpoint_handoff_and_system_note() {
        assert_eq!(
            format_entry(&entry(
                7,
                EntryKind::Checkpoint {
                    summary: "summary of earlier work".to_owned(),
                    summarized_entries: Vec::new(),
                    kept_entries: Vec::new(),
                    turn_context: None,
                }
            )),
            "[7] checkpoint: summary of earlier work"
        );
        assert_eq!(
            format_entry(&entry(
                8,
                EntryKind::Handoff {
                    summary: "done for now".to_owned(),
                    summarized_entries: Vec::new(),
                    kept_entries: Vec::new(),
                    turn_context: None,
                }
            )),
            "[8] handoff: done for now"
        );
        assert_eq!(
            format_entry(&entry(
                9,
                EntryKind::SystemNote {
                    text: "Run stopped: stop requested".to_owned()
                }
            )),
            "[9] system: Run stopped: stop requested"
        );
    }

    #[test]
    fn format_entry_renders_attention_and_answer() {
        let attention_id = agent_core::AttentionId::new("attn-1").expect("attention id");
        assert_eq!(
            format_entry(&entry(
                9,
                EntryKind::Attention {
                    id: attention_id.clone(),
                    prompt: "Which colour?".to_owned(),
                    kind: AttentionKind::Question,
                }
            )),
            "[9] attention attn-1 (question): Which colour?"
        );
        assert_eq!(
            format_entry(&entry(
                10,
                EntryKind::Attention {
                    id: attention_id.clone(),
                    prompt: "Allow `shell`?".to_owned(),
                    kind: AttentionKind::Approval,
                }
            )),
            "[10] attention attn-1 (approval): Allow `shell`?"
        );
        assert_eq!(
            format_entry(&entry(
                11,
                EntryKind::Answer {
                    attention_id: attention_id.clone(),
                    answer: AnswerValue::Approved,
                }
            )),
            "[11] answer attn-1: approved"
        );
        assert_eq!(
            format_entry(&entry(
                12,
                EntryKind::Answer {
                    attention_id: attention_id.clone(),
                    answer: AnswerValue::Rejected,
                }
            )),
            "[12] answer attn-1: rejected"
        );
        assert_eq!(
            format_entry(&entry(
                13,
                EntryKind::Answer {
                    attention_id,
                    answer: AnswerValue::Text("blue".to_owned()),
                }
            )),
            "[13] answer attn-1: blue"
        );
    }

    #[test]
    fn format_entry_renders_child_entries_and_unknown() {
        let child = ConversationId::new("me/scout").expect("child id");
        assert_eq!(
            format_entry(&entry(
                14,
                EntryKind::ChildSpawned {
                    child_id: child.clone(),
                    request: "check the tests".to_owned(),
                }
            )),
            "[14] child spawned me/scout: check the tests"
        );
        assert_eq!(
            format_entry(&entry(
                15,
                EntryKind::ChildReported {
                    child_id: child,
                    report: "all green".to_owned(),
                }
            )),
            "[15] child reported me/scout: all green"
        );
        assert_eq!(
            format_entry(&entry(16, EntryKind::Unknown)),
            "[16] unknown entry"
        );
    }

    #[test]
    fn format_ask_record_renders_one_line() {
        let record = AskRecord {
            conversation: "me".to_owned(),
            attention_id: agent_core::AttentionId::new("attn-1").expect("attention id"),
            prompt: "Which\ncolour?".to_owned(),
            kind: AttentionKind::Question,
        };
        assert_eq!(
            format_ask_record(&record),
            "conversation=me attention=attn-1 kind=question prompt=Which colour?"
        );
    }
}
