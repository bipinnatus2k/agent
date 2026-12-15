//! Loading and validating `agent.toml`.
//!
//! The effective configuration is built in three layers:
//!
//! 1. Built-in defaults, available as [`Config::default`].
//! 2. The contents of `agent.toml`, parsed by [`Config::from_toml`].
//! 3. Command-line overrides, applied by [`Config::with_overrides`].
//!
//! Every layer is optional: an empty file is a valid configuration, and each
//! omitted section or field keeps the value from the layer below.
//!
//! The loader reports everything at once instead of stopping at the first
//! mistake. A [`ConfigError`] carries every problem found in the file, each
//! tagged with the dotted path of the offending value (for example
//! `agents.chief.max_children`) and a message that says how to fix it. Unknown
//! keys are errors on purpose, so a typo such as `max_childrens` fails loudly
//! instead of being silently ignored.
//!
//! Values are validated while the file is read, so a [`Config`] returned by the
//! loader never contains an out-of-range value. Durations in the file are
//! written as `"never"`, `"12h"`, `"30m"`, `"45s"` or combinations such as
//! `"2h 15m"`; archive retention is `"forever"` or `"<n> days"`. Cron
//! expressions are only shape-checked for now: exactly five whitespace-separated
//! fields, each containing only digits and the characters `* / , -`. Real
//! scheduling comes later.

// The CLI that consumes this module arrives in a later change. Until then the
// binary target does not reference the configuration API, so dead-code analysis
// would report every item here as unused. The unit tests exercise all of it.
#![cfg_attr(not(test), allow(dead_code))]

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use toml::Table;
use toml::Value;

/// The effective configuration, after all three layers have been applied.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Config {
    /// Restate ingress settings (`[restate]`).
    pub restate: RestateConfig,
    /// Model definitions, keyed by the name agents use to refer to them
    /// (`[models.<name>]`).
    pub models: BTreeMap<String, ModelConfig>,
    /// Agent settings (`[agents.default]` and `[agents.<name>]`).
    pub agents: AgentsConfig,
    /// Shell settings (`[shell]`).
    pub shell: ShellConfig,
    /// Permission rules (`[permissions]`).
    pub permissions: PermissionsConfig,
    /// Archive settings (`[archive]`).
    pub archive: ArchiveConfig,
    /// Attention timeout settings (`[ask]`).
    pub ask: AskConfig,
    /// Runtime limits (`[limits]`).
    pub limits: LimitsConfig,
    /// Scheduled inputs (`[[schedule]]`).
    pub schedule: Vec<ScheduleConfig>,
    /// Log filter level. It has no key in `agent.toml` and can only be set
    /// through [`Overrides`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_level: Option<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            restate: RestateConfig::default(),
            models: BTreeMap::from([("main".to_owned(), ModelConfig::default())]),
            agents: AgentsConfig::default(),
            shell: ShellConfig::default(),
            permissions: PermissionsConfig::default(),
            archive: ArchiveConfig::default(),
            ask: AskConfig::default(),
            limits: LimitsConfig::default(),
            schedule: Vec::new(),
            log_level: None,
        }
    }
}

impl Config {
    /// Parses the text of `agent.toml` on top of the built-in defaults.
    ///
    /// A leading `~` in `archive.dir` and in every agent's `root` is expanded
    /// to the home directory. When [`dirs::home_dir`] returns `None` the value
    /// is left as written. Relative roots stay relative; they are resolved
    /// later against the working directory.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] containing every problem in the file: a TOML
    /// syntax error (with its line and column), unknown keys, values of the
    /// wrong type, values below their minimum, and references to models that
    /// do not exist.
    pub fn from_toml(text: &str) -> Result<Self, ConfigError> {
        let table: Table = match text.parse::<Table>() {
            Ok(table) => table,
            Err(error) => {
                return Err(ConfigError {
                    problems: vec![ConfigProblem {
                        path: "agent.toml".to_owned(),
                        message: error.to_string(),
                    }],
                });
            }
        };

        let mut config = Self::default();
        let mut problems = Problems::default();
        parse_root(&table, &mut config, &mut problems);
        config.expand_tilde_paths();
        config.validate(&mut problems);
        problems.into_result()?;
        Ok(config)
    }

    /// Applies command-line overrides as the final configuration layer.
    ///
    /// Overrides win over the file: `model` and `root` replace the value for
    /// the default agent and for every named agent, because a flag is meant to
    /// apply to the whole run. The result is validated again, so an override
    /// that names a model missing from `[models]` is an error.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if an override leaves the configuration
    /// invalid, for example when [`Overrides::model`] names a model that is
    /// not defined.
    pub fn with_overrides(mut self, overrides: &Overrides) -> Result<Self, ConfigError> {
        let mut problems = Problems::default();

        if let Some(url) = &overrides.restate_url {
            if url.trim().is_empty() {
                problems.push(
                    "restate.url",
                    "must not be empty; pass a URL such as \"http://127.0.0.1:8080\"",
                );
            } else {
                self.restate.url.clone_from(url);
            }
        }

        if let Some(model) = &overrides.model {
            if model.trim().is_empty() {
                problems.push(
                    "agents.default.model",
                    "must not be empty; use the name of an entry in [models], for example \"main\"",
                );
            } else {
                self.agents.default.model.clone_from(model);
                for agent in self.agents.named.values_mut() {
                    agent.model.clone_from(model);
                }
            }
        }

        if let Some(root) = &overrides.root {
            self.agents.default.root.clone_from(root);
            for agent in self.agents.named.values_mut() {
                agent.root.clone_from(root);
            }
        }

        if let Some(level) = &overrides.log_level {
            self.log_level = Some(level.clone());
        }

        self.expand_tilde_paths();
        self.validate(&mut problems);
        problems.into_result()?;
        Ok(self)
    }

    /// Returns the model definition for `name`, if one exists.
    pub fn model(&self, name: &str) -> Option<&ModelConfig> {
        self.models.get(name)
    }

    /// Expands a leading `~` in `archive.dir` and in every agent's `root`.
    fn expand_tilde_paths(&mut self) {
        self.archive.dir = expand_tilde(&self.archive.dir);
        self.agents.default.root = expand_tilde(&self.agents.default.root);
        for agent in self.agents.named.values_mut() {
            agent.root = expand_tilde(&agent.root);
        }
    }

    /// Checks references that span sections, currently every agent's model.
    fn validate(&self, problems: &mut Problems) {
        validate_model_reference(
            &self.agents.default.model,
            "agents.default.model",
            &self.models,
            problems,
        );
        for (name, agent) in &self.agents.named {
            validate_model_reference(
                &agent.model,
                &format!("agents.{name}.model"),
                &self.models,
                problems,
            );
        }
    }
}

/// Settings of the Restate ingress (`[restate]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RestateConfig {
    /// Restate ingress URL.
    pub url: String,
}

impl Default for RestateConfig {
    fn default() -> Self {
        Self {
            url: "http://127.0.0.1:8080".to_owned(),
        }
    }
}

/// One model definition (`[models.<name>]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Model identifier as the provider library names it.
    pub name: String,
    /// Name of the environment variable that holds the API key.
    pub api_key_env: String,
    /// Optional custom provider endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
}

impl Default for ModelConfig {
    /// The built-in definition of the model called `main`.
    fn default() -> Self {
        Self {
            name: "deepseek/deepseek-chat".to_owned(),
            api_key_env: "DEEPSEEK_API_KEY".to_owned(),
            base_url: None,
        }
    }
}

/// Agent settings: `[agents.default]` plus optional named overrides.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentsConfig {
    /// Settings every agent inherits (`[agents.default]`).
    pub default: AgentConfig,
    /// Named agents, already merged over [`AgentsConfig::default`] field by
    /// field (`[agents.<name>]`).
    #[serde(flatten)]
    pub named: BTreeMap<String, AgentConfig>,
}

impl AgentsConfig {
    /// Returns the agent called `name`; `"default"` returns the default agent.
    pub fn get(&self, name: &str) -> Option<&AgentConfig> {
        if name == "default" {
            Some(&self.default)
        } else {
            self.named.get(name)
        }
    }
}

/// Settings of one agent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentConfig {
    /// Name of an entry in `[models]`.
    pub model: String,
    /// Optional path to the instructions file.
    pub instructions: Option<String>,
    /// Root directory for file tools. A leading `~` is expanded; a relative
    /// path stays relative until the working directory is known.
    pub root: String,
    /// Maximum number of Children an agent may have at once. Zero is allowed.
    pub max_children: u32,
    /// Maximum number of Steps in one Run.
    pub max_steps: u32,
    /// Maximum lifetime of one Hand, in seconds.
    pub max_hand_seconds: u64,
    /// What to answer when an Attention times out.
    pub hand_timeout_answer: TimeoutAnswer,
    /// How images are sent to the model.
    pub vision: Vision,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            model: "main".to_owned(),
            instructions: None,
            root: ".".to_owned(),
            max_children: 8,
            max_steps: 200,
            max_hand_seconds: 600,
            hand_timeout_answer: TimeoutAnswer::Reject,
            vision: Vision::Auto,
        }
    }
}

impl AgentConfig {
    /// The maximum lifetime of one Hand as a [`Duration`].
    pub fn max_hand_timeout(&self) -> Duration {
        Duration::from_secs(self.max_hand_seconds)
    }
}

/// How an agent handles images.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Vision {
    /// Send images when the model supports them.
    Auto,
    /// Always send images.
    Always,
    /// Never send images.
    Never,
}

/// The answer sent when an Attention times out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimeoutAnswer {
    /// Reject the pending action.
    Reject,
    /// Deny the pending action.
    Deny,
}

/// Shell settings (`[shell]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShellConfig {
    /// Which shell program the Hand uses.
    pub program: ShellProgram,
    /// Commands that need no approval; they must not change anything.
    pub readonly_commands: Vec<String>,
}

impl Default for ShellConfig {
    fn default() -> Self {
        Self {
            program: ShellProgram::Auto,
            readonly_commands: [
                "ls",
                "cat",
                "head",
                "tail",
                "rg",
                "grep",
                "find",
                "git status",
                "git log",
                "git diff",
                "pwd",
                "which",
            ]
            .iter()
            .map(|command| (*command).to_owned())
            .collect(),
        }
    }
}

/// Which shell program a Hand runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShellProgram {
    /// Pick the platform's native shell.
    Auto,
    /// Use bash.
    Bash,
    /// Use PowerShell.
    Powershell,
}

/// Permission settings (`[permissions]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionsConfig {
    /// Verdict for actions that match no rule.
    pub default: Verdict,
    /// Rules in file order. The most specific rule wins; a map would lose the
    /// order, so the rules stay in a vector.
    pub rules: Vec<PermissionRule>,
}

impl Default for PermissionsConfig {
    fn default() -> Self {
        Self {
            default: Verdict::Ask,
            rules: vec![
                PermissionRule {
                    pattern: "shell cargo *".to_owned(),
                    verdict: Verdict::Auto,
                },
                PermissionRule {
                    pattern: "shell git push*".to_owned(),
                    verdict: Verdict::Ask,
                },
                PermissionRule {
                    pattern: "read .ssh/**".to_owned(),
                    verdict: Verdict::Deny,
                },
            ],
        }
    }
}

/// One permission rule: a pattern and the verdict it produces.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionRule {
    /// Rule pattern, for example `shell cargo *`.
    pub pattern: String,
    /// Verdict for actions that match the pattern.
    pub verdict: Verdict,
}

/// Whether an action runs automatically, asks a human first, or is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// Run without asking.
    Auto,
    /// Ask a human first.
    Ask,
    /// Refuse the action.
    Deny,
}

/// Archive settings (`[archive]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArchiveConfig {
    /// Directory that holds archived transcripts. A leading `~` is expanded.
    pub dir: String,
    /// Tool output larger than this many bytes is archived.
    pub large_output_bytes: u64,
    /// Archive a transcript after this many days without activity.
    pub compress_after_days: u32,
    /// How long archived transcripts are kept.
    pub retention: ArchiveRetention,
}

impl Default for ArchiveConfig {
    fn default() -> Self {
        Self {
            dir: "~/.agent/archive".to_owned(),
            large_output_bytes: 65_536,
            compress_after_days: 7,
            retention: ArchiveRetention::Forever,
        }
    }
}

/// How long archived transcripts are kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArchiveRetention {
    /// Keep transcripts indefinitely.
    Forever,
    /// Keep transcripts for this many days.
    Days(u32),
}

impl ArchiveRetention {
    /// The retention period as a [`Duration`], or `None` when transcripts are
    /// kept forever.
    pub fn duration(&self) -> Option<Duration> {
        match *self {
            Self::Forever => None,
            Self::Days(days) => Some(Duration::from_secs(u64::from(days) * 86_400)),
        }
    }
}

/// Attention settings (`[ask]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AskConfig {
    /// How long to wait for an Answer.
    pub timeout: AskTimeout,
    /// What to answer when the wait times out.
    pub on_timeout: TimeoutAnswer,
}

impl Default for AskConfig {
    fn default() -> Self {
        Self {
            timeout: AskTimeout::Never,
            on_timeout: TimeoutAnswer::Reject,
        }
    }
}

/// How long the runtime waits for an Answer to an Attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AskTimeout {
    /// Wait indefinitely.
    Never,
    /// Wait for the given duration.
    After(Duration),
}

impl AskTimeout {
    /// The timeout as a [`Duration`], or `None` when the runtime waits forever.
    pub fn duration(&self) -> Option<Duration> {
        match *self {
            Self::Never => None,
            Self::After(duration) => Some(duration),
        }
    }
}

/// Runtime limits (`[limits]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LimitsConfig {
    /// Maximum number of Hand calls in one Step.
    pub max_hand_calls_per_step: u32,
    /// Number of retries for transient failures.
    pub transient_retries: u32,
}

impl Default for LimitsConfig {
    fn default() -> Self {
        Self {
            max_hand_calls_per_step: 8,
            transient_retries: 5,
        }
    }
}

/// One scheduled input (`[[schedule]]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduleConfig {
    /// Cron expression. Only the shape is validated for now: exactly five
    /// whitespace-separated fields, each containing only digits and the
    /// characters `* / , -`. Real scheduling is implemented later.
    pub every: String,
    /// Agent that receives the input.
    pub to: String,
    /// Message delivered as the input.
    pub message: String,
}

impl Default for ScheduleConfig {
    fn default() -> Self {
        Self {
            every: String::new(),
            to: "default".to_owned(),
            message: String::new(),
        }
    }
}

impl ScheduleConfig {
    /// The whitespace-separated fields of the cron expression. A validated
    /// schedule always has exactly five.
    pub fn cron_fields(&self) -> Vec<&str> {
        self.every.split_whitespace().collect()
    }
}

/// Values the CLI sets from flags, applied as the last configuration layer.
///
/// Every field is optional; [`Overrides::default`] changes nothing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Overrides {
    /// Replaces `restate.url`.
    pub restate_url: Option<String>,
    /// Name of a model in `[models]`, applied to every agent.
    pub model: Option<String>,
    /// Root directory for file tools, applied to every agent.
    pub root: Option<String>,
    /// Log filter level.
    pub log_level: Option<String>,
}

/// One problem found while loading the configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigProblem {
    /// Dotted path of the offending value, for example
    /// `agents.chief.max_children`.
    pub path: String,
    /// Human-readable description that includes how to fix the value.
    pub message: String,
}

impl fmt::Display for ConfigProblem {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}: {}", self.path, self.message)
    }
}

/// Every problem found while loading the configuration, reported together.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{}", render_problems(.problems))]
pub struct ConfigError {
    problems: Vec<ConfigProblem>,
}

impl ConfigError {
    /// The individual problems, in the order they were discovered.
    pub fn problems(&self) -> &[ConfigProblem] {
        &self.problems
    }

    /// Consumes the error and returns the individual problems.
    pub fn into_problems(self) -> Vec<ConfigProblem> {
        self.problems
    }
}

/// Renders all problems, one per line. A single problem renders as
/// `path: message`.
fn render_problems(problems: &[ConfigProblem]) -> String {
    problems
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n")
}

/// Accumulates problems so that the loader can report every one of them.
#[derive(Debug, Default)]
struct Problems {
    items: Vec<ConfigProblem>,
}

impl Problems {
    fn push(&mut self, path: impl Into<String>, message: impl Into<String>) {
        self.items.push(ConfigProblem {
            path: path.into(),
            message: message.into(),
        });
    }

    fn into_result(self) -> Result<(), ConfigError> {
        if self.items.is_empty() {
            Ok(())
        } else {
            Err(ConfigError {
                problems: self.items,
            })
        }
    }
}

const ROOT_KEYS: &[&str] = &[
    "restate",
    "models",
    "agents",
    "shell",
    "permissions",
    "archive",
    "ask",
    "limits",
    "schedule",
];
const RESTATE_KEYS: &[&str] = &["url"];
const MODEL_KEYS: &[&str] = &["name", "api_key_env", "base_url"];
const AGENT_KEYS: &[&str] = &[
    "model",
    "instructions",
    "root",
    "max_children",
    "max_steps",
    "max_hand_seconds",
    "hand_timeout_answer",
    "vision",
];
const SHELL_KEYS: &[&str] = &["program", "readonly_commands"];
const ARCHIVE_KEYS: &[&str] = &[
    "dir",
    "large_output_bytes",
    "compress_after_days",
    "retention",
];
const ASK_KEYS: &[&str] = &["timeout", "on_timeout"];
const LIMITS_KEYS: &[&str] = &["max_hand_calls_per_step", "transient_retries"];
const SCHEDULE_KEYS: &[&str] = &["every", "to", "message"];

/// Applies the root table of `agent.toml` on top of the built-in defaults.
fn parse_root(table: &Table, config: &mut Config, problems: &mut Problems) {
    for key in table.keys() {
        if !ROOT_KEYS.contains(&key.as_str()) {
            problems.push(
                key.as_str(),
                format!(
                    "unknown key; remove it or use one of: {}",
                    ROOT_KEYS.join(", ")
                ),
            );
        }
    }

    if let Some(value) = table.get("restate") {
        parse_restate(value, &mut config.restate, problems);
    }
    if let Some(value) = table.get("models") {
        parse_models(value, &mut config.models, problems);
    }
    if let Some(value) = table.get("agents") {
        parse_agents(value, &mut config.agents, problems);
    }
    if let Some(value) = table.get("shell") {
        parse_shell(value, &mut config.shell, problems);
    }
    if let Some(value) = table.get("permissions") {
        parse_permissions(value, &mut config.permissions, problems);
    }
    if let Some(value) = table.get("archive") {
        parse_archive(value, &mut config.archive, problems);
    }
    if let Some(value) = table.get("ask") {
        parse_ask(value, &mut config.ask, problems);
    }
    if let Some(value) = table.get("limits") {
        parse_limits(value, &mut config.limits, problems);
    }
    if let Some(value) = table.get("schedule") {
        config.schedule = parse_schedule(value, problems);
    }
}

fn parse_restate(value: &Value, restate: &mut RestateConfig, problems: &mut Problems) {
    let Some(table) = expect_table(value, "restate", problems) else {
        return;
    };
    report_unknown_keys(table, "restate", RESTATE_KEYS, problems);
    if let Some(url) = table.get("url")
        && let Some(url) = expect_string(url, "restate.url", problems)
    {
        restate.url = url.to_owned();
    }
}

fn parse_models(
    value: &Value,
    models: &mut BTreeMap<String, ModelConfig>,
    problems: &mut Problems,
) {
    let Some(table) = expect_table(value, "models", problems) else {
        return;
    };
    if table.is_empty() {
        // An empty [models] table says nothing, so the built-in main stays.
        return;
    }
    models.clear();
    for (name, entry) in table {
        let path = format!("models.{name}");
        let Some(model_table) = expect_table(entry, &path, problems) else {
            continue;
        };
        report_unknown_keys(model_table, &path, MODEL_KEYS, problems);

        let mut model = ModelConfig {
            name: String::new(),
            api_key_env: String::new(),
            base_url: None,
        };
        let is_main = name == "main";
        read_model_name(model_table, &path, is_main, &mut model.name, problems);
        read_api_key_env(
            model_table,
            &path,
            is_main,
            &mut model.api_key_env,
            problems,
        );
        if let Some(base_url) = model_table.get("base_url") {
            let field_path = format!("{path}.base_url");
            if let Some(base_url) = expect_string(base_url, &field_path, problems) {
                model.base_url = Some(base_url.to_owned());
            }
        }
        models.insert(name.clone(), model);
    }
}

fn read_model_name(
    table: &Table,
    path: &str,
    is_main: bool,
    target: &mut String,
    problems: &mut Problems,
) {
    let field_path = format!("{path}.name");
    match table.get("name") {
        Some(value) => match expect_string(value, &field_path, problems) {
            Some(text) if !text.trim().is_empty() => *target = text.to_owned(),
            Some(_) => problems.push(
                &field_path,
                "must not be empty; set the model identifier as the provider names it, for example \"deepseek/deepseek-chat\"",
            ),
            None => {}
        },
        None if is_main => *target = ModelConfig::default().name,
        None => problems.push(
            &field_path,
            "missing; add name = \"deepseek/deepseek-chat\" so the provider knows which model to call",
        ),
    }
}

fn read_api_key_env(
    table: &Table,
    path: &str,
    is_main: bool,
    target: &mut String,
    problems: &mut Problems,
) {
    let field_path = format!("{path}.api_key_env");
    match table.get("api_key_env") {
        Some(value) => match expect_string(value, &field_path, problems) {
            Some(text) if !text.trim().is_empty() => *target = text.to_owned(),
            Some(_) => problems.push(
                &field_path,
                "must not be empty; name the environment variable that holds the API key, for example \"DEEPSEEK_API_KEY\"",
            ),
            None => {}
        },
        None if is_main => *target = ModelConfig::default().api_key_env,
        None => problems.push(
            &field_path,
            "missing; add api_key_env = \"DEEPSEEK_API_KEY\" naming the variable that holds the API key",
        ),
    }
}

fn parse_agents(value: &Value, agents: &mut AgentsConfig, problems: &mut Problems) {
    let Some(table) = expect_table(value, "agents", problems) else {
        return;
    };

    // `default` is parsed first, no matter where it appears in the file, so
    // named agents always inherit the file's default values.
    let mut default = AgentConfig::default();
    if let Some(value) = table.get("default")
        && let Some(default_table) = expect_table(value, "agents.default", problems)
    {
        apply_agent_fields(default_table, "agents.default", &mut default, problems);
    }
    agents.default = default;

    agents.named.clear();
    for (name, entry) in table {
        if name == "default" {
            continue;
        }
        let path = format!("agents.{name}");
        let Some(agent_table) = expect_table(entry, &path, problems) else {
            continue;
        };
        let mut agent = agents.default.clone();
        apply_agent_fields(agent_table, &path, &mut agent, problems);
        agents.named.insert(name.clone(), agent);
    }
}

fn apply_agent_fields(table: &Table, path: &str, agent: &mut AgentConfig, problems: &mut Problems) {
    report_unknown_keys(table, path, AGENT_KEYS, problems);

    if let Some(value) = table.get("model") {
        let field_path = format!("{path}.model");
        if let Some(model) = expect_string(value, &field_path, problems) {
            if model.trim().is_empty() {
                problems.push(
                    &field_path,
                    "must not be empty; use the name of an entry in [models], for example \"main\"",
                );
            } else {
                agent.model = model.to_owned();
            }
        }
    }
    if let Some(value) = table.get("instructions") {
        let field_path = format!("{path}.instructions");
        if let Some(instructions) = expect_string(value, &field_path, problems) {
            agent.instructions = Some(instructions.to_owned());
        }
    }
    if let Some(value) = table.get("root") {
        let field_path = format!("{path}.root");
        if let Some(root) = expect_string(value, &field_path, problems) {
            agent.root = root.to_owned();
        }
    }
    apply_min_u32(
        table,
        "max_children",
        path,
        0,
        &mut agent.max_children,
        problems,
    );
    apply_min_u32(table, "max_steps", path, 1, &mut agent.max_steps, problems);
    apply_min_u64(
        table,
        "max_hand_seconds",
        path,
        1,
        &mut agent.max_hand_seconds,
        problems,
    );
    if let Some(value) = table.get("hand_timeout_answer") {
        let field_path = format!("{path}.hand_timeout_answer");
        if let Some(answer) = parse_timeout_answer(value, &field_path, problems) {
            agent.hand_timeout_answer = answer;
        }
    }
    if let Some(value) = table.get("vision") {
        let field_path = format!("{path}.vision");
        if let Some(vision) = parse_vision(value, &field_path, problems) {
            agent.vision = vision;
        }
    }
}

fn parse_shell(value: &Value, shell: &mut ShellConfig, problems: &mut Problems) {
    let Some(table) = expect_table(value, "shell", problems) else {
        return;
    };
    report_unknown_keys(table, "shell", SHELL_KEYS, problems);

    if let Some(program) = table.get("program")
        && let Some(program) = parse_shell_program(program, "shell.program", problems)
    {
        shell.program = program;
    }
    if let Some(commands) = table.get("readonly_commands")
        && let Some(commands) = read_string_array(
            commands,
            "shell.readonly_commands",
            "list each read-only command as a quoted string, for example \"ls\"",
            problems,
        )
    {
        shell.readonly_commands = commands;
    }
}

fn parse_permissions(value: &Value, permissions: &mut PermissionsConfig, problems: &mut Problems) {
    let Some(table) = expect_table(value, "permissions", problems) else {
        return;
    };

    let mut rules = Vec::with_capacity(table.len());
    for (pattern, value) in table {
        let path = format!("permissions.{pattern}");
        if pattern == "default" {
            if let Some(verdict) = parse_verdict(value, &path, problems) {
                permissions.default = verdict;
            }
        } else if let Some(verdict) = parse_verdict(value, &path, problems) {
            rules.push(PermissionRule {
                pattern: pattern.clone(),
                verdict,
            });
        }
    }
    // A rule the file states replaces the built-in rule with the same pattern; every other
    // built-in rule stays, first, in its built-in order. The file's own rules come after, in
    // file order. Writing one convenience rule must not silently drop a protection. This does
    // not depend on the file's rules being sorted, because they are looked up by pattern.
    let restated: HashMap<&str, Verdict> = rules
        .iter()
        .map(|rule| (rule.pattern.as_str(), rule.verdict))
        .collect();
    let built_in = std::mem::take(&mut permissions.rules);
    let mut merged: Vec<PermissionRule> = Vec::with_capacity(built_in.len() + rules.len());
    for rule in &built_in {
        merged.push(match restated.get(rule.pattern.as_str()) {
            Some(&verdict) => PermissionRule {
                pattern: rule.pattern.clone(),
                verdict,
            },
            None => rule.clone(),
        });
    }
    let is_built_in = |pattern: &str| built_in.iter().any(|rule| rule.pattern == pattern);
    merged.extend(rules.into_iter().filter(|rule| !is_built_in(&rule.pattern)));
    permissions.rules = merged;
}

fn parse_archive(value: &Value, archive: &mut ArchiveConfig, problems: &mut Problems) {
    let Some(table) = expect_table(value, "archive", problems) else {
        return;
    };
    report_unknown_keys(table, "archive", ARCHIVE_KEYS, problems);

    if let Some(dir) = table.get("dir")
        && let Some(dir) = expect_string(dir, "archive.dir", problems)
    {
        archive.dir = dir.to_owned();
    }
    apply_min_u64(
        table,
        "large_output_bytes",
        "archive",
        1024,
        &mut archive.large_output_bytes,
        problems,
    );
    apply_min_u32(
        table,
        "compress_after_days",
        "archive",
        1,
        &mut archive.compress_after_days,
        problems,
    );
    if let Some(retention) = table.get("retention")
        && let Some(retention) = parse_retention(retention, "archive.retention", problems)
    {
        archive.retention = retention;
    }
}

fn parse_ask(value: &Value, ask: &mut AskConfig, problems: &mut Problems) {
    let Some(table) = expect_table(value, "ask", problems) else {
        return;
    };
    report_unknown_keys(table, "ask", ASK_KEYS, problems);

    if let Some(timeout) = table.get("timeout")
        && let Some(timeout) = parse_ask_timeout(timeout, "ask.timeout", problems)
    {
        ask.timeout = timeout;
    }
    if let Some(on_timeout) = table.get("on_timeout")
        && let Some(on_timeout) = parse_timeout_answer(on_timeout, "ask.on_timeout", problems)
    {
        ask.on_timeout = on_timeout;
    }
}

fn parse_limits(value: &Value, limits: &mut LimitsConfig, problems: &mut Problems) {
    let Some(table) = expect_table(value, "limits", problems) else {
        return;
    };
    report_unknown_keys(table, "limits", LIMITS_KEYS, problems);

    apply_min_u32(
        table,
        "max_hand_calls_per_step",
        "limits",
        1,
        &mut limits.max_hand_calls_per_step,
        problems,
    );
    apply_min_u32(
        table,
        "transient_retries",
        "limits",
        0,
        &mut limits.transient_retries,
        problems,
    );
}

fn parse_schedule(value: &Value, problems: &mut Problems) -> Vec<ScheduleConfig> {
    let array = match value {
        Value::Array(array) => array,
        other => {
            problems.push(
                "schedule",
                format!(
                    "expected an array of tables, found {}; write one [[schedule]] block per entry",
                    other.type_str()
                ),
            );
            return Vec::new();
        }
    };

    let mut schedule = Vec::with_capacity(array.len());
    for (index, entry) in array.iter().enumerate() {
        let path = format!("schedule[{index}]");
        let Some(table) = expect_table(entry, &path, problems) else {
            continue;
        };
        report_unknown_keys(table, &path, SCHEDULE_KEYS, problems);

        let mut item = ScheduleConfig::default();
        let every_path = format!("{path}.every");
        match table.get("every") {
            Some(value) => {
                if let Some(every) = expect_string(value, &every_path, problems) {
                    if validate_cron(every) {
                        item.every = every.to_owned();
                    } else {
                        problems.push(
                            &every_path,
                            format!(
                                "invalid cron expression {every:?}; expected exactly 5 whitespace-separated fields, each made of digits and the characters * / , - (only the shape is checked for now)"
                            ),
                        );
                    }
                }
            }
            None => problems.push(
                &every_path,
                "missing; add every = \"0 9 * * 1-5\" (a 5-field cron expression)",
            ),
        }
        if let Some(value) = table.get("to") {
            let field_path = format!("{path}.to");
            if let Some(to) = expect_string(value, &field_path, problems) {
                item.to = to.to_owned();
            }
        }
        if let Some(value) = table.get("message") {
            let field_path = format!("{path}.message");
            if let Some(message) = expect_string(value, &field_path, problems) {
                item.message = message.to_owned();
            }
        }
        schedule.push(item);
    }
    schedule
}

/// Reads a string array, reporting the path of every item that is not a
/// string. Returns `None` if any item is invalid.
fn read_string_array(
    value: &Value,
    path: &str,
    fix: &str,
    problems: &mut Problems,
) -> Option<Vec<String>> {
    let Value::Array(array) = value else {
        problems.push(
            path,
            format!(
                "expected an array of strings, found {}; {fix}",
                value.type_str()
            ),
        );
        return None;
    };

    let mut items = Vec::with_capacity(array.len());
    let mut valid = true;
    for (index, item) in array.iter().enumerate() {
        let item_path = format!("{path}[{index}]");
        if let Value::String(item) = item {
            items.push(item.clone());
        } else {
            problems.push(
                &item_path,
                format!("expected a string, found {}; {fix}", item.type_str()),
            );
            valid = false;
        }
    }
    if valid { Some(items) } else { None }
}

fn parse_verdict(value: &Value, path: &str, problems: &mut Problems) -> Option<Verdict> {
    let text = expect_string(value, path, problems)?;
    match text {
        "auto" => Some(Verdict::Auto),
        "ask" => Some(Verdict::Ask),
        "deny" => Some(Verdict::Deny),
        other => {
            unknown_value(other, path, &["auto", "ask", "deny"], problems);
            None
        }
    }
}

fn parse_vision(value: &Value, path: &str, problems: &mut Problems) -> Option<Vision> {
    let text = expect_string(value, path, problems)?;
    match text {
        "auto" => Some(Vision::Auto),
        "always" => Some(Vision::Always),
        "never" => Some(Vision::Never),
        other => {
            unknown_value(other, path, &["auto", "always", "never"], problems);
            None
        }
    }
}

fn parse_timeout_answer(
    value: &Value,
    path: &str,
    problems: &mut Problems,
) -> Option<TimeoutAnswer> {
    let text = expect_string(value, path, problems)?;
    match text {
        "reject" => Some(TimeoutAnswer::Reject),
        "deny" => Some(TimeoutAnswer::Deny),
        other => {
            unknown_value(other, path, &["reject", "deny"], problems);
            None
        }
    }
}

fn parse_shell_program(value: &Value, path: &str, problems: &mut Problems) -> Option<ShellProgram> {
    let text = expect_string(value, path, problems)?;
    match text {
        "auto" => Some(ShellProgram::Auto),
        "bash" => Some(ShellProgram::Bash),
        "powershell" => Some(ShellProgram::Powershell),
        other => {
            unknown_value(other, path, &["auto", "bash", "powershell"], problems);
            None
        }
    }
}

fn parse_ask_timeout(value: &Value, path: &str, problems: &mut Problems) -> Option<AskTimeout> {
    let text = expect_string(value, path, problems)?.trim();
    if text == "never" {
        return Some(AskTimeout::Never);
    }
    match parse_duration(text) {
        Some(duration) => Some(AskTimeout::After(duration)),
        None => {
            problems.push(
                path,
                format!(
                    "invalid duration {text:?}; write \"never\" or a duration such as \"12h\", \"30m\", \"45s\" or \"2h 15m\""
                ),
            );
            None
        }
    }
}

fn parse_retention(value: &Value, path: &str, problems: &mut Problems) -> Option<ArchiveRetention> {
    let text = expect_string(value, path, problems)?.trim();
    if text == "forever" {
        return Some(ArchiveRetention::Forever);
    }

    let mut parts = text.split_whitespace();
    let number = parts.next();
    let unit = parts.next();
    let trailing = parts.next();
    let shape_is_valid = unit == Some("days") && trailing.is_none();
    if !shape_is_valid {
        problems.push(
            path,
            format!(
                "invalid retention {text:?}; write \"forever\" or \"<n> days\" with n at least 1, for example \"7 days\""
            ),
        );
        return None;
    }

    match number {
        Some(number) => match number.parse::<u64>() {
            Ok(0) => problems.push(
                path,
                format!("invalid retention {text:?}; the number of days must be at least 1"),
            ),
            Ok(days) => match u32::try_from(days) {
                Ok(days) => return Some(ArchiveRetention::Days(days)),
                Err(_) => problems.push(
                    path,
                    format!(
                        "invalid retention {text:?}; the number of days must be at most {}",
                        u32::MAX
                    ),
                ),
            },
            Err(_) => problems.push(
                path,
                format!(
                    "invalid retention {text:?}; write \"forever\" or \"<n> days\" with n at least 1, for example \"7 days\""
                ),
            ),
        },
        None => problems.push(
            path,
            format!(
                "invalid retention {text:?}; write \"forever\" or \"<n> days\" with n at least 1, for example \"7 days\""
            ),
        ),
    }
    None
}

/// Parses a duration such as `12h`, `30m`, `45s`, `2h 15m` or `1h30m`.
/// Units are seconds, minutes and hours; components may be separated by
/// whitespace or written next to each other.
fn parse_duration(text: &str) -> Option<Duration> {
    let bytes = text.as_bytes();
    let mut index = 0;
    let mut total = 0_u64;
    let mut components = 0_usize;

    while index < bytes.len() {
        while index < bytes.len() && bytes[index].is_ascii_whitespace() {
            index += 1;
        }
        if index == bytes.len() {
            break;
        }

        let digits_start = index;
        let mut value = 0_u64;
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            value = value
                .checked_mul(10)?
                .checked_add(u64::from(bytes[index] - b'0'))?;
            index += 1;
        }
        if index == digits_start {
            return None;
        }

        let unit = *bytes.get(index)?;
        index += 1;
        let seconds = match unit {
            b's' => value,
            b'm' => value.checked_mul(60)?,
            b'h' => value.checked_mul(3_600)?,
            _ => return None,
        };
        total = total.checked_add(seconds)?;
        components += 1;
    }

    if components == 0 {
        None
    } else {
        Some(Duration::from_secs(total))
    }
}

/// Shape-check only: exactly five whitespace-separated fields, each containing
/// only digits and the characters `* / , -`. Real cron parsing comes later.
fn validate_cron(text: &str) -> bool {
    let fields = text.split_whitespace().collect::<Vec<_>>();
    fields.len() == 5
        && fields.iter().all(|field| {
            !field.is_empty()
                && field.chars().all(|character| {
                    character.is_ascii_digit() || matches!(character, '*' | '/' | ',' | '-')
                })
        })
}

fn apply_min_u32(
    table: &Table,
    key: &str,
    path: &str,
    minimum: u32,
    target: &mut u32,
    problems: &mut Problems,
) {
    let Some(value) = table.get(key) else {
        return;
    };
    let field_path = format!("{path}.{key}");
    let Some(number) = expect_integer(value, &field_path, problems) else {
        return;
    };
    if number < i64::from(minimum) {
        problems.push(
            &field_path,
            format!("{number} is below the minimum of {minimum}"),
        );
    } else {
        match u32::try_from(number) {
            Ok(number) => *target = number,
            Err(_) => problems.push(
                &field_path,
                format!("{number} is above the maximum of {}", u32::MAX),
            ),
        }
    }
}

fn apply_min_u64(
    table: &Table,
    key: &str,
    path: &str,
    minimum: u64,
    target: &mut u64,
    problems: &mut Problems,
) {
    let Some(value) = table.get(key) else {
        return;
    };
    let field_path = format!("{path}.{key}");
    let Some(number) = expect_integer(value, &field_path, problems) else {
        return;
    };
    let minimum_i64 = i64::try_from(minimum).unwrap_or(i64::MAX);
    if number < minimum_i64 {
        problems.push(
            &field_path,
            format!("{number} is below the minimum of {minimum}"),
        );
    } else if let Ok(number) = u64::try_from(number) {
        *target = number;
    }
}

fn expect_table<'a>(value: &'a Value, path: &str, problems: &mut Problems) -> Option<&'a Table> {
    match value {
        Value::Table(table) => Some(table),
        other => {
            problems.push(
                path,
                format!(
                    "expected a table, found {}; write a [{path}] section",
                    other.type_str()
                ),
            );
            None
        }
    }
}

fn expect_string<'a>(value: &'a Value, path: &str, problems: &mut Problems) -> Option<&'a str> {
    match value {
        Value::String(text) => Some(text),
        other => {
            problems.push(
                path,
                format!(
                    "expected a string, found {}; write the value in quotes",
                    other.type_str()
                ),
            );
            None
        }
    }
}

fn expect_integer(value: &Value, path: &str, problems: &mut Problems) -> Option<i64> {
    match value {
        Value::Integer(number) => Some(*number),
        other => {
            problems.push(
                path,
                format!(
                    "expected an integer, found {}; write a plain number such as 200",
                    other.type_str()
                ),
            );
            None
        }
    }
}

fn report_unknown_keys(table: &Table, path: &str, known: &[&str], problems: &mut Problems) {
    for key in table.keys() {
        if !known.contains(&key.as_str()) {
            problems.push(
                format!("{path}.{key}"),
                format!("unknown key; remove it or use one of: {}", known.join(", ")),
            );
        }
    }
}

fn unknown_value(text: &str, path: &str, allowed: &[&str], problems: &mut Problems) {
    problems.push(
        path,
        format!("unknown value {text:?}; use one of: {}", allowed.join(", ")),
    );
}

fn validate_model_reference(
    model: &str,
    path: &str,
    models: &BTreeMap<String, ModelConfig>,
    problems: &mut Problems,
) {
    if models.contains_key(model) {
        return;
    }
    let fix = if models.is_empty() {
        "no models are defined; add a [models.<name>] table".to_owned()
    } else {
        format!(
            "use one of: {}",
            models
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    problems.push(
        path,
        format!("model {model:?} is not defined in [models]; {fix}"),
    );
}

/// Expands a leading `~` (alone, or followed by a path separator) to the home
/// directory. Any other value, including `~name`, is returned unchanged. When
/// the home directory is unknown, the value is also left unchanged.
fn expand_tilde(value: &str) -> String {
    let Some(rest) = value.strip_prefix('~') else {
        return value.to_owned();
    };
    let relative = if rest.is_empty() {
        ""
    } else if let Some(rest) = rest.strip_prefix('/') {
        rest
    } else if let Some(rest) = rest.strip_prefix('\\') {
        rest
    } else {
        return value.to_owned();
    };

    let Some(home) = dirs::home_dir() else {
        return value.to_owned();
    };
    if relative.is_empty() {
        return home.to_string_lossy().into_owned();
    }

    let mut path = home;
    for component in relative.split(['/', '\\']).filter(|part| !part.is_empty()) {
        path.push(component);
    }
    path.to_string_lossy().into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(text: &str) -> Config {
        Config::from_toml(text).expect("configuration should be valid")
    }

    fn problems(text: &str) -> Vec<ConfigProblem> {
        Config::from_toml(text)
            .expect_err("configuration should be rejected")
            .into_problems()
    }

    fn has_problem(problems: &[ConfigProblem], path: &str, needle: &str) -> bool {
        problems
            .iter()
            .any(|problem| problem.path == path && problem.message.contains(needle))
    }

    fn expected_archive_dir() -> String {
        match dirs::home_dir() {
            Some(home) => home
                .join(".agent")
                .join("archive")
                .to_string_lossy()
                .into_owned(),
            None => "~/.agent/archive".to_owned(),
        }
    }

    #[test]
    fn built_in_defaults_are_exact() {
        let config = Config::default();

        assert_eq!(config.restate.url, "http://127.0.0.1:8080");

        assert_eq!(config.models.len(), 1);
        let main = config.model("main").expect("main model");
        assert_eq!(main.name, "deepseek/deepseek-chat");
        assert_eq!(main.api_key_env, "DEEPSEEK_API_KEY");
        assert_eq!(main.base_url, None);

        let agent = &config.agents.default;
        assert_eq!(agent.model, "main");
        assert_eq!(agent.instructions, None);
        assert_eq!(agent.root, ".");
        assert_eq!(agent.max_children, 8);
        assert_eq!(agent.max_steps, 200);
        assert_eq!(agent.max_hand_seconds, 600);
        assert_eq!(agent.hand_timeout_answer, TimeoutAnswer::Reject);
        assert_eq!(agent.vision, Vision::Auto);
        assert_eq!(agent.max_hand_timeout(), Duration::from_secs(600));
        assert!(config.agents.named.is_empty());

        assert_eq!(config.shell.program, ShellProgram::Auto);
        assert_eq!(
            config
                .shell
                .readonly_commands
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            vec![
                "ls",
                "cat",
                "head",
                "tail",
                "rg",
                "grep",
                "find",
                "git status",
                "git log",
                "git diff",
                "pwd",
                "which",
            ]
        );

        assert_eq!(config.permissions.default, Verdict::Ask);
        assert_eq!(
            config.permissions.rules,
            vec![
                PermissionRule {
                    pattern: "shell cargo *".to_owned(),
                    verdict: Verdict::Auto,
                },
                PermissionRule {
                    pattern: "shell git push*".to_owned(),
                    verdict: Verdict::Ask,
                },
                PermissionRule {
                    pattern: "read .ssh/**".to_owned(),
                    verdict: Verdict::Deny,
                },
            ]
        );

        assert_eq!(config.archive.dir, "~/.agent/archive");
        assert_eq!(config.archive.large_output_bytes, 65_536);
        assert_eq!(config.archive.compress_after_days, 7);
        assert_eq!(config.archive.retention, ArchiveRetention::Forever);
        assert_eq!(config.archive.retention.duration(), None);

        assert_eq!(config.ask.timeout, AskTimeout::Never);
        assert_eq!(config.ask.timeout.duration(), None);
        assert_eq!(config.ask.on_timeout, TimeoutAnswer::Reject);

        assert_eq!(config.limits.max_hand_calls_per_step, 8);
        assert_eq!(config.limits.transient_retries, 5);

        assert!(config.schedule.is_empty());
        assert_eq!(config.log_level, None);
    }

    #[test]
    fn empty_file_equals_defaults_except_expanded_archive_dir() {
        let config = Config::from_toml("").expect("empty file");
        let mut expected = Config::default();
        expected.archive.dir = expected_archive_dir();
        assert_eq!(config, expected);

        // An empty [models] table is equally silent and keeps the default model.
        let config = Config::from_toml("[models]\n").expect("empty models table");
        assert_eq!(config, expected);
    }

    #[test]
    fn full_file_preserves_every_value() {
        let config = parsed(
            r#"
[restate]
url = "http://example.com:9090"

[models.main]
name = "openai/gpt-4o"
api_key_env = "OPENAI_API_KEY"
base_url = "https://api.example.com/v1"

[agents.default]
model = "main"
instructions = "agent.md"
root = "work"
max_children = 4
max_steps = 50
max_hand_seconds = 120
hand_timeout_answer = "deny"
vision = "always"

[agents.chief]
instructions = "chief.md"
max_children = 16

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
compress_after_days = 3
retention = "5 days"

[ask]
timeout = "2h 15m"
on_timeout = "deny"

[limits]
max_hand_calls_per_step = 2
transient_retries = 0

[[schedule]]
every = "0 9 * * 1-5"
to = "chief"
message = "morning report"
"#,
        );

        assert_eq!(config.restate.url, "http://example.com:9090");
        assert_eq!(config.models.len(), 1);
        let main = config.model("main").expect("main model");
        assert_eq!(main.name, "openai/gpt-4o");
        assert_eq!(main.api_key_env, "OPENAI_API_KEY");
        assert_eq!(main.base_url.as_deref(), Some("https://api.example.com/v1"));

        let default = &config.agents.default;
        assert_eq!(default.model, "main");
        assert_eq!(default.instructions.as_deref(), Some("agent.md"));
        assert_eq!(default.root, "work");
        assert_eq!(default.max_children, 4);
        assert_eq!(default.max_steps, 50);
        assert_eq!(default.max_hand_seconds, 120);
        assert_eq!(default.hand_timeout_answer, TimeoutAnswer::Deny);
        assert_eq!(default.vision, Vision::Always);

        let chief = config.agents.get("chief").expect("chief agent");
        assert_eq!(chief.instructions.as_deref(), Some("chief.md"));
        assert_eq!(chief.max_children, 16);
        assert_eq!(chief.max_steps, 50);
        assert_eq!(chief.root, "work");
        assert_eq!(chief.model, "main");
        assert_eq!(chief.vision, Vision::Always);
        assert_eq!(chief.hand_timeout_answer, TimeoutAnswer::Deny);

        assert_eq!(config.shell.program, ShellProgram::Bash);
        assert_eq!(
            config
                .shell
                .readonly_commands
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            vec!["ls", "pwd"]
        );

        assert_eq!(config.permissions.default, Verdict::Deny);
        // Built-in rules first (the two the file restates take its verdict, the one it omits
        // stays), then the rules the file adds, in file order.
        assert_eq!(
            config
                .permissions
                .rules
                .iter()
                .map(|rule| (rule.pattern.as_str(), rule.verdict))
                .collect::<Vec<_>>(),
            vec![
                ("shell cargo *", Verdict::Auto),
                ("shell git push*", Verdict::Ask),
                ("read .ssh/**", Verdict::Deny),
                ("shell rm *", Verdict::Ask),
            ]
        );

        assert_eq!(config.archive.dir, "/var/archive");
        assert_eq!(config.archive.large_output_bytes, 4096);
        assert_eq!(config.archive.compress_after_days, 3);
        assert_eq!(config.archive.retention, ArchiveRetention::Days(5));
        assert_eq!(
            config.archive.retention.duration(),
            Some(Duration::from_secs(5 * 86_400))
        );

        assert_eq!(
            config.ask.timeout,
            AskTimeout::After(Duration::from_secs(8_100))
        );
        assert_eq!(
            config.ask.timeout.duration(),
            Some(Duration::from_secs(8_100))
        );
        assert_eq!(config.ask.on_timeout, TimeoutAnswer::Deny);

        assert_eq!(config.limits.max_hand_calls_per_step, 2);
        assert_eq!(config.limits.transient_retries, 0);

        assert_eq!(config.schedule.len(), 1);
        let schedule = &config.schedule[0];
        assert_eq!(schedule.every, "0 9 * * 1-5");
        assert_eq!(schedule.to, "chief");
        assert_eq!(schedule.message, "morning report");
        assert_eq!(schedule.cron_fields(), vec!["0", "9", "*", "*", "1-5"]);
    }

    #[test]
    fn named_agent_overrides_default_field_by_field() {
        let config = parsed(
            r#"
[agents.default]
root = "work"
max_steps = 50

[agents.chief]
instructions = "chief.md"
max_children = 16
"#,
        );

        let default = &config.agents.default;
        assert_eq!(default.root, "work");
        assert_eq!(default.max_steps, 50);
        assert_eq!(default.max_children, 8);

        assert_eq!(config.agents.named.len(), 1);
        let chief = config.agents.get("chief").expect("chief agent");
        assert_eq!(chief.instructions.as_deref(), Some("chief.md"));
        assert_eq!(chief.max_children, 16);
        assert_eq!(chief.max_steps, 50);
        assert_eq!(chief.root, "work");
        assert_eq!(chief.model, "main");
        assert_eq!(chief.max_hand_seconds, 600);
        assert_eq!(chief.hand_timeout_answer, TimeoutAnswer::Reject);
        assert_eq!(chief.vision, Vision::Auto);
    }

    #[test]
    fn only_declared_models_appear() {
        let config = parsed(
            r#"
[models.fast]
name = "openai/gpt-4o-mini"
api_key_env = "OPENAI_API_KEY"

[agents.default]
model = "fast"
"#,
        );

        assert_eq!(
            config.models.keys().map(String::as_str).collect::<Vec<_>>(),
            vec!["fast"]
        );
        let fast = config.model("fast").expect("fast model");
        assert_eq!(fast.name, "openai/gpt-4o-mini");
        assert_eq!(fast.api_key_env, "OPENAI_API_KEY");
        assert_eq!(fast.base_url, None);
        assert_eq!(config.agents.default.model, "fast");
    }

    #[test]
    fn custom_model_requires_name_and_api_key_env() {
        let problems = problems(
            r#"
[models.fast]

[agents.default]
model = "fast"
"#,
        );
        assert_eq!(problems.len(), 2);
        assert!(has_problem(&problems, "models.fast.name", "missing"));
        assert!(has_problem(&problems, "models.fast.api_key_env", "missing"));
    }

    #[test]
    fn unknown_key_is_rejected_with_its_path() {
        let agent_problems = problems(
            r#"
[agents.default]
max_childrens = 4
"#,
        );
        assert_eq!(agent_problems.len(), 1);
        assert_eq!(agent_problems[0].path, "agents.default.max_childrens");
        assert!(agent_problems[0].message.contains("unknown key"));
        assert!(agent_problems[0].message.contains("max_children"));

        let root_problems = problems("[unknown]\nvalue = 1\n");
        assert_eq!(root_problems.len(), 1);
        assert_eq!(root_problems[0].path, "unknown");
        assert!(root_problems[0].message.contains("unknown key"));
    }

    #[test]
    fn unknown_key_inside_every_section_is_rejected() {
        for (text, path) in [
            ("[restate]\nuri = \"x\"\n", "restate.uri"),
            ("[models.main]\nkey = \"x\"\n", "models.main.key"),
            ("[shell]\nshell = \"bash\"\n", "shell.shell"),
            ("[archive]\ndirectory = \"x\"\n", "archive.directory"),
            ("[ask]\ntimeout_seconds = 1\n", "ask.timeout_seconds"),
            ("[limits]\nretries = 1\n", "limits.retries"),
            (
                "[[schedule]]\nevery = \"* * * * *\"\nwhere = \"default\"\n",
                "schedule[0].where",
            ),
        ] {
            let problems = problems(text);
            assert!(
                has_problem(&problems, path, "unknown key"),
                "expected unknown key at {path}, got {problems:?}"
            );
        }
    }

    #[test]
    fn unknown_model_reference_is_rejected() {
        let problems = problems(
            r#"
[agents.default]
model = "ghost"

[agents.chief]
model = "missing"
"#,
        );
        assert_eq!(problems.len(), 2);
        assert!(has_problem(
            &problems,
            "agents.default.model",
            "not defined"
        ));
        assert!(has_problem(&problems, "agents.chief.model", "not defined"));
        assert!(has_problem(&problems, "agents.default.model", "main"));
    }

    #[test]
    fn every_minimum_is_enforced() {
        let problems = problems(
            r#"
[agents.default]
max_children = -1
max_steps = 0
max_hand_seconds = 0

[archive]
large_output_bytes = 1023
compress_after_days = 0

[limits]
max_hand_calls_per_step = 0
transient_retries = -1
"#,
        );

        assert_eq!(problems.len(), 7, "{problems:?}");
        assert!(has_problem(
            &problems,
            "agents.default.max_children",
            "minimum of 0"
        ));
        assert!(has_problem(
            &problems,
            "agents.default.max_steps",
            "minimum of 1"
        ));
        assert!(has_problem(
            &problems,
            "agents.default.max_hand_seconds",
            "minimum of 1"
        ));
        assert!(has_problem(
            &problems,
            "archive.large_output_bytes",
            "minimum of 1024"
        ));
        assert!(has_problem(
            &problems,
            "archive.compress_after_days",
            "minimum of 1"
        ));
        assert!(has_problem(
            &problems,
            "limits.max_hand_calls_per_step",
            "minimum of 1"
        ));
        assert!(has_problem(
            &problems,
            "limits.transient_retries",
            "minimum of 0"
        ));
    }

    #[test]
    fn zero_max_children_is_allowed() {
        let config = parsed("[agents.default]\nmax_children = 0\n");
        assert_eq!(config.agents.default.max_children, 0);
    }

    #[test]
    fn several_problems_are_reported_together() {
        let problems = problems(
            r#"
[agents.default]
model = "ghost"
max_steps = 0
typo_key = 1

[archive]
large_output_bytes = 10
"#,
        );
        assert!(problems.len() >= 3, "{problems:?}");
        assert!(has_problem(
            &problems,
            "agents.default.model",
            "not defined"
        ));
        assert!(has_problem(
            &problems,
            "agents.default.max_steps",
            "minimum of 1"
        ));
        assert!(has_problem(
            &problems,
            "agents.default.typo_key",
            "unknown key"
        ));
        assert!(has_problem(
            &problems,
            "archive.large_output_bytes",
            "minimum of 1024"
        ));
    }

    #[test]
    fn every_ask_timeout_form_is_parsed() {
        for (text, expected) in [
            ("never", AskTimeout::Never),
            ("12h", AskTimeout::After(Duration::from_secs(43_200))),
            ("30m", AskTimeout::After(Duration::from_secs(1_800))),
            ("45s", AskTimeout::After(Duration::from_secs(45))),
            ("2h 15m", AskTimeout::After(Duration::from_secs(8_100))),
            ("1h30m", AskTimeout::After(Duration::from_secs(5_400))),
            (" 12h ", AskTimeout::After(Duration::from_secs(43_200))),
        ] {
            let config = parsed(&format!("[ask]\ntimeout = \"{text}\"\n"));
            assert_eq!(config.ask.timeout, expected, "timeout {text:?}");
        }
    }

    #[test]
    fn invalid_ask_timeout_is_rejected() {
        for text in ["", "12x", "abc", "12", "-5m", "1.5h", "2h 15", "12H"] {
            let problems = problems(&format!("[ask]\ntimeout = \"{text}\"\n"));
            assert_eq!(problems.len(), 1, "timeout {text:?}");
            assert_eq!(problems[0].path, "ask.timeout");
            assert!(
                problems[0].message.contains("duration"),
                "timeout {text:?}: {}",
                problems[0].message
            );
        }
    }

    #[test]
    fn every_retention_form_is_parsed() {
        for (text, expected) in [
            ("forever", ArchiveRetention::Forever),
            ("7 days", ArchiveRetention::Days(7)),
            ("1 days", ArchiveRetention::Days(1)),
            (" 30 days ", ArchiveRetention::Days(30)),
        ] {
            let config = parsed(&format!("[archive]\nretention = \"{text}\"\n"));
            assert_eq!(config.archive.retention, expected, "retention {text:?}");
        }
        assert_eq!(
            ArchiveRetention::Days(1).duration(),
            Some(Duration::from_secs(86_400))
        );
    }

    #[test]
    fn invalid_retention_is_rejected() {
        for text in [
            "0 days", "7 day", "7", "weekly", "-1 days", "days", "1.5 days",
        ] {
            let problems = problems(&format!("[archive]\nretention = \"{text}\"\n"));
            assert_eq!(problems.len(), 1, "retention {text:?}");
            assert_eq!(problems[0].path, "archive.retention");
            assert!(
                problems[0].message.contains("retention"),
                "retention {text:?}: {}",
                problems[0].message
            );
        }
    }

    #[test]
    fn cron_shape_is_validated() {
        for expression in ["0 9 * * 1-5", "*/5 0,30 1-5 * *", "* * * * *"] {
            let config = parsed(&format!("[[schedule]]\nevery = \"{expression}\"\n"));
            assert_eq!(config.schedule.len(), 1);
            assert_eq!(config.schedule[0].every, expression);
            assert_eq!(config.schedule[0].cron_fields().len(), 5);
        }

        for expression in [
            "",
            "0 9 * *",
            "0 9 * * 1-5 extra",
            "0 9 * * MON",
            "0 9 * * ?",
        ] {
            let problems = problems(&format!("[[schedule]]\nevery = \"{expression}\"\n"));
            assert_eq!(problems.len(), 1, "cron {expression:?}");
            assert_eq!(problems[0].path, "schedule[0].every");
            assert!(
                problems[0].message.contains("cron expression"),
                "cron {expression:?}: {}",
                problems[0].message
            );
        }
    }

    #[test]
    fn schedule_defaults_and_missing_every() {
        let config = parsed("[[schedule]]\nevery = \"* * * * *\"\n");
        assert_eq!(config.schedule[0].to, "default");
        assert_eq!(config.schedule[0].message, "");

        let problems = problems("[[schedule]]\nto = \"default\"\n");
        assert_eq!(problems.len(), 1);
        assert_eq!(problems[0].path, "schedule[0].every");
        assert!(problems[0].message.contains("missing"));
    }

    #[test]
    fn leading_tilde_is_expanded_only_where_expected() {
        let config = parsed(
            r#"
[agents.default]
root = "~/workspace"
instructions = "~/agent.md"

[agents.chief]
root = "~"

[agents.literal]
root = "~notahome"

[archive]
dir = "~/archive"
"#,
        );

        match dirs::home_dir() {
            Some(home) => {
                assert_eq!(
                    std::path::PathBuf::from(&config.agents.default.root),
                    home.join("workspace")
                );
                assert_eq!(
                    std::path::PathBuf::from(&config.agents.get("chief").unwrap().root),
                    home
                );
                assert_eq!(
                    std::path::PathBuf::from(&config.archive.dir),
                    home.join("archive")
                );
            }
            None => {
                assert_eq!(config.agents.default.root, "~/workspace");
                assert_eq!(config.agents.get("chief").unwrap().root, "~");
                assert_eq!(config.archive.dir, "~/archive");
            }
        }

        // A leading ~ that is not followed by a separator is not expanded.
        assert_eq!(config.agents.get("literal").unwrap().root, "~notahome");
        // Only archive.dir and agents.*.root are expanded, not instructions.
        assert_eq!(
            config.agents.default.instructions.as_deref(),
            Some("~/agent.md")
        );

        let config = parsed("[agents.default]\nroot = \"./relative\"\n");
        assert_eq!(config.agents.default.root, "./relative");
    }

    #[test]
    fn permission_rules_keep_file_order() {
        let config = parsed(
            r#"
[permissions]
default = "deny"
"read z/**" = "deny"
"shell a" = "auto"
"shell m*" = "ask"
"#,
        );

        assert_eq!(config.permissions.default, Verdict::Deny);
        let rules = || {
            config
                .permissions
                .rules
                .iter()
                .map(|rule| (rule.pattern.as_str(), rule.verdict))
                .collect::<Vec<_>>()
        };
        // The file's rules come last, in file order.
        assert_eq!(
            rules().split_at(rules().len() - 3).1.to_vec(),
            vec![
                ("read z/**", Verdict::Deny),
                ("shell a", Verdict::Auto),
                ("shell m*", Verdict::Ask),
            ]
        );
        // and the built-in rules the file did not restate are still there.
        for (pattern, verdict) in [
            ("shell cargo *", Verdict::Auto),
            ("shell git push*", Verdict::Ask),
            ("read .ssh/**", Verdict::Deny),
        ] {
            assert!(rules().contains(&(pattern, verdict)), "missing {pattern}");
        }
        assert!(
            config
                .permissions
                .rules
                .iter()
                .all(|rule| rule.pattern != "default")
        );
    }

    #[test]
    fn rule_order_does_not_depend_on_the_file_being_sorted() {
        // File rules arrive in file order, which here is not alphabetical. Built-in rules must
        // still come first, each once, and the file's additions must follow in file order.
        let config = Config::from_toml(
            "[permissions]\n\"read z/**\" = \"deny\"\n\"shell a\" = \"auto\"\n\"shell m*\" = \"ask\"\n",
        )
        .unwrap();
        assert_eq!(
            config
                .permissions
                .rules
                .iter()
                .map(|rule| rule.pattern.as_str())
                .collect::<Vec<_>>(),
            vec![
                "shell cargo *",
                "shell git push*",
                "read .ssh/**",
                "read z/**",
                "shell a",
                "shell m*",
            ]
        );
    }

    #[test]
    fn writing_one_rule_keeps_the_built_in_protections() {
        // Adding a convenience rule must not drop the protections that were there by default.
        let config = parsed(
            r#"
[permissions]
"shell cargo *" = "auto"
"#,
        );
        let verdict = |pattern: &str| {
            config
                .permissions
                .rules
                .iter()
                .find(|rule| rule.pattern == pattern)
                .map(|rule| rule.verdict)
        };
        assert_eq!(verdict("read .ssh/**"), Some(Verdict::Deny));
        assert_eq!(verdict("shell git push*"), Some(Verdict::Ask));
        // The same pattern is stated once, not twice.
        assert_eq!(
            config
                .permissions
                .rules
                .iter()
                .filter(|rule| rule.pattern == "shell cargo *")
                .count(),
            1
        );
    }

    #[test]
    fn restating_a_built_in_rule_replaces_only_that_one() {
        // A rule that is restated takes the file's verdict, once; the others are untouched.
        let config = parsed(
            r#"
[permissions]
"shell git push*" = "auto"
"#,
        );
        let verdict = |pattern: &str| {
            config
                .permissions
                .rules
                .iter()
                .find(|rule| rule.pattern == pattern)
                .map(|rule| rule.verdict)
        };
        assert_eq!(verdict("shell git push*"), Some(Verdict::Auto));
        assert_eq!(verdict("read .ssh/**"), Some(Verdict::Deny));
        assert_eq!(
            config
                .permissions
                .rules
                .iter()
                .filter(|rule| rule.pattern == "shell git push*")
                .count(),
            1
        );
    }

    #[test]
    fn invalid_enum_values_are_rejected() {
        for (text, path) in [
            ("[shell]\nprogram = \"zsh\"\n", "shell.program"),
            (
                "[agents.default]\nvision = \"sometimes\"\n",
                "agents.default.vision",
            ),
            (
                "[agents.default]\nhand_timeout_answer = \"maybe\"\n",
                "agents.default.hand_timeout_answer",
            ),
            ("[ask]\non_timeout = \"ignore\"\n", "ask.on_timeout"),
            (
                "[permissions]\n\"shell x\" = \"maybe\"\n",
                "permissions.shell x",
            ),
        ] {
            let problems = problems(text);
            assert_eq!(problems.len(), 1, "{text}");
            assert_eq!(problems[0].path, path);
            assert!(problems[0].message.contains("unknown value"));
        }
    }

    #[test]
    fn wrong_types_are_rejected_with_paths() {
        for (text, path) in [
            (
                "[agents.default]\nmax_steps = \"many\"\n",
                "agents.default.max_steps",
            ),
            ("[restate]\nurl = 5\n", "restate.url"),
            (
                "[shell]\nreadonly_commands = \"ls\"\n",
                "shell.readonly_commands",
            ),
            (
                "[shell]\nreadonly_commands = [\"ls\", 5]\n",
                "shell.readonly_commands[1]",
            ),
            ("[archive]\nretention = 7\n", "archive.retention"),
            ("agents = 5\n", "agents"),
            ("schedule = 5\n", "schedule"),
        ] {
            let problems = problems(text);
            assert!(!problems.is_empty(), "{text}");
            assert!(
                problems.iter().any(|problem| problem.path == path),
                "{text}: expected {path}, got {problems:?}"
            );
        }
    }

    #[test]
    fn overrides_replace_values() {
        let config = parsed("");
        let overrides = Overrides {
            restate_url: Some("http://localhost:9999".to_owned()),
            model: Some("main".to_owned()),
            root: Some("~/workspace".to_owned()),
            log_level: Some("debug".to_owned()),
        };
        let config = config.with_overrides(&overrides).expect("overrides apply");

        assert_eq!(config.restate.url, "http://localhost:9999");
        assert_eq!(config.agents.default.model, "main");
        match dirs::home_dir() {
            Some(home) => assert_eq!(
                std::path::PathBuf::from(&config.agents.default.root),
                home.join("workspace")
            ),
            None => assert_eq!(config.agents.default.root, "~/workspace"),
        }
        assert_eq!(config.log_level.as_deref(), Some("debug"));
    }

    #[test]
    fn override_model_applies_to_named_agents_and_is_revalidated() {
        let config = parsed(
            r#"
[models.main]

[models.fast]
name = "openai/gpt-4o-mini"
api_key_env = "OPENAI_API_KEY"

[agents.default]
model = "main"

[agents.chief]
model = "main"
"#,
        );
        let overrides = Overrides {
            model: Some("fast".to_owned()),
            ..Overrides::default()
        };
        let config = config.with_overrides(&overrides).expect("model exists");
        assert_eq!(config.agents.default.model, "fast");
        assert_eq!(config.agents.get("chief").unwrap().model, "fast");

        let config = parsed("");
        let error = config
            .with_overrides(&Overrides {
                model: Some("missing".to_owned()),
                ..Overrides::default()
            })
            .expect_err("model does not exist");
        assert_eq!(error.problems().len(), 1);
        assert_eq!(error.problems()[0].path, "agents.default.model");
        assert!(error.problems()[0].message.contains("not defined"));
    }

    #[test]
    fn toml_syntax_error_reports_line_and_column() {
        let error = Config::from_toml("[restate\nurl = \"http://127.0.0.1:8080\"\n")
            .expect_err("syntax error");
        assert_eq!(error.problems().len(), 1);
        assert_eq!(error.problems()[0].path, "agent.toml");
        assert!(
            error.problems()[0].message.contains("line 1"),
            "{}",
            error.problems()[0].message
        );
        assert!(
            error.problems()[0].message.contains("column"),
            "{}",
            error.problems()[0].message
        );
    }

    #[test]
    fn error_display_is_path_then_message() {
        let error = Config::from_toml("[agents.default]\nmax_steps = 0\n")
            .expect_err("max_steps is too small");
        assert_eq!(
            error.to_string(),
            "agents.default.max_steps: 0 is below the minimum of 1"
        );
    }

    #[test]
    fn effective_config_can_be_printed() {
        let config = parsed(
            r#"
[agents.chief]
instructions = "chief.md"

[ask]
timeout = "2h 15m"

[archive]
retention = "5 days"

[[schedule]]
every = "0 9 * * 1-5"
message = "morning report"
"#,
        );

        let text = toml::to_string(&config).expect("effective configuration should serialize");
        assert!(text.contains("[agents.chief]"), "{text}");
        assert!(text.contains("instructions = \"chief.md\""), "{text}");
        assert!(text.contains("[archive]"), "{text}");
        assert!(text.contains("retention"), "{text}");
        assert!(text.contains("[[schedule]]"), "{text}");
        assert!(text.contains("morning report"), "{text}");
    }
}
