//! The runtime's own configuration, independent of any configuration-file loader.
//!
//! The CLI maps its `agent.toml` into a [`RuntimeConfig`]; the runtime itself never reads a
//! config file. Every field is public so a caller can start from [`RuntimeConfig::new`] or
//! [`RuntimeConfig::for_tests`] and adjust only what it needs.

use std::path::{Path, PathBuf};
use std::time::Duration;

use agent_core::{
    DEFAULT_LARGE_OUTPUT_THRESHOLD, DEFAULT_OUTPUT_PREVIEW_BYTES, RuleError, RuleSet,
    ToolOutputPolicy, Verdict,
};
use agent_hand::ShellChoice;
use agent_model::Limits;

/// The configuration of one named model the runtime can call.
///
/// The `name` is the alias used by [`RuntimeConfig::default_model`] and the
/// [`crate::ModelProvider`]; `model_name`, `api_key_env` and `base_url` are passed to the
/// `agent-model` `genai` adapter unchanged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelConfig {
    /// Logical name used to select this model inside the runtime.
    pub name: String,
    /// Provider model name understood by the model adapter, for example `deepseek/deepseek-chat`.
    pub model_name: String,
    /// Name of the environment variable that holds the API key.
    pub api_key_env: String,
    /// Optional base URL that replaces the provider's default endpoint.
    pub base_url: Option<String>,
}

impl ModelConfig {
    /// Creates a model configuration pointing at a model and an API-key variable.
    pub fn new(
        name: impl Into<String>,
        model_name: impl Into<String>,
        api_key_env: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            model_name: model_name.into(),
            api_key_env: api_key_env.into(),
            base_url: None,
        }
    }

    /// Sets an explicit base URL for this model.
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }
}

/// The Answer the runtime records for an Attention whose wait times out before a human answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeoutAnswer {
    /// Record the Answer as [`agent_core::AnswerValue::Rejected`].
    Reject,
    /// Record the Answer as the text `"denied"`.
    Deny,
}

/// Everything the runtime needs to run Conversations.
#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    /// Named model configurations available to the runtime.
    pub models: Vec<ModelConfig>,
    /// Name of the model configuration used by Conversations.
    pub default_model: String,
    /// Directory of the append-only archive.
    pub archive_dir: PathBuf,
    /// Default working root used when a Conversation has no root override.
    pub default_root: PathBuf,
    /// Permission rules consulted for Hand tool calls.
    pub permissions: RuleSet,
    /// Extra program names treated as read-only for a `shell` call that would otherwise ask.
    ///
    /// The built-in list in `agent-hand` is always consulted first; this list adds program names
    /// on top of it.
    pub readonly_commands: Vec<String>,
    /// Shell used by a local Hand.
    pub shell: ShellChoice,
    /// Names of plugins selected for Conversations.
    pub plugins: Vec<String>,
    /// Sampling limits passed to model requests.
    pub model_limits: Limits,
    /// Tool outputs larger than this many bytes are stored in the archive and replaced by a
    /// preview in the Transcript. Defaults to [`DEFAULT_LARGE_OUTPUT_THRESHOLD`].
    pub large_output_bytes: usize,
    /// The agent's own standing instructions, included in the system prompt's Instructions slot
    /// before plugin instructions. Empty or whitespace-only text is skipped.
    pub instructions: Option<String>,
    /// How long an Attention waits for a human Answer before the runtime answers it itself, or
    /// `None` to wait forever.
    pub ask_timeout: Option<Duration>,
    /// The Answer used when an Attention raised by the `ask` tool times out.
    pub ask_on_timeout: TimeoutAnswer,
    /// The Answer used when an Attention for a Hand tool approval times out.
    pub hand_timeout_answer: TimeoutAnswer,
    /// Maximum number of Children one Conversation may spawn.
    pub max_children: usize,
    /// Maximum number of Steps one Run may take.
    pub max_steps: u32,
    /// Default per-command timeout for Hand commands, in seconds.
    pub max_hand_seconds: u64,
    /// Maximum number of Hand tool calls processed in one Step.
    pub max_hand_calls_per_step: usize,
    /// Maximum attempts for a transient model-call failure inside a journaled `ctx.run`.
    pub transient_retries: u32,
}

impl RuntimeConfig {
    /// Creates a configuration with the runtime defaults and no model entries.
    ///
    /// The default permission verdict is [`Verdict::Ask`]. Add models with [`Self::with_model`]
    /// and select one with [`Self::with_default_model`].
    ///
    /// # Errors
    ///
    /// Returns [`RuleError`] if the default rule set cannot be constructed; with no rules this
    /// never happens in practice.
    pub fn new(
        archive_dir: impl Into<PathBuf>,
        default_root: impl Into<PathBuf>,
    ) -> Result<Self, RuleError> {
        Ok(Self {
            models: Vec::new(),
            default_model: "default".to_owned(),
            archive_dir: archive_dir.into(),
            default_root: default_root.into(),
            permissions: RuleSet::new(Vec::new(), Verdict::Ask)?,
            readonly_commands: Vec::new(),
            shell: ShellChoice::Auto,
            plugins: vec!["builtin".to_owned()],
            model_limits: Limits::default(),
            large_output_bytes: DEFAULT_LARGE_OUTPUT_THRESHOLD,
            instructions: None,
            ask_timeout: None,
            ask_on_timeout: TimeoutAnswer::Reject,
            hand_timeout_answer: TimeoutAnswer::Reject,
            max_children: 8,
            max_steps: 200,
            max_hand_seconds: 600,
            max_hand_calls_per_step: 8,
            transient_retries: 5,
        })
    }

    /// Creates a configuration suited to tests: all permissions are `Auto`, the built-in plugin
    /// is selected, and one dummy model configuration named `model` is installed.
    ///
    /// The dummy model never needs a real API key because tests supply a
    /// [`crate::FixedModelProvider`]; the provider ignores the model configuration.
    ///
    /// # Errors
    ///
    /// Returns [`RuleError`] if the allow-all rule set cannot be constructed; with no rules this
    /// never happens in practice.
    pub fn for_tests(
        archive_dir: impl Into<PathBuf>,
        default_root: impl Into<PathBuf>,
        model: impl Into<String>,
    ) -> Result<Self, RuleError> {
        let model_name = model.into();
        let mut config = Self::new(archive_dir, default_root)?;
        config.permissions = RuleSet::new(Vec::new(), Verdict::Auto)?;
        config.models = vec![ModelConfig::new(
            model_name.clone(),
            "test-model",
            "TEST_API_KEY",
        )];
        config.default_model = model_name;
        Ok(config)
    }

    /// Adds a model configuration and, when this is the first model, makes it the default.
    pub fn with_model(mut self, model: ModelConfig) -> Self {
        if self.models.is_empty() {
            self.default_model = model.name.clone();
        }
        self.models.push(model);
        self
    }

    /// Sets the default model name.
    pub fn with_default_model(mut self, name: impl Into<String>) -> Self {
        self.default_model = name.into();
        self
    }

    /// Replaces the permission rules.
    pub fn with_permissions(mut self, permissions: RuleSet) -> Self {
        self.permissions = permissions;
        self
    }

    /// Sets the shell used by a local Hand.
    pub fn with_shell(mut self, shell: ShellChoice) -> Self {
        self.shell = shell;
        self
    }

    /// Replaces the selected plugin names.
    pub fn with_plugins(mut self, plugins: Vec<String>) -> Self {
        self.plugins = plugins;
        self
    }

    /// Replaces the model sampling limits.
    pub fn with_model_limits(mut self, limits: Limits) -> Self {
        self.model_limits = limits;
        self
    }

    /// Looks up a named model configuration.
    pub fn model_config(&self, name: &str) -> Option<&ModelConfig> {
        self.models.iter().find(|model| model.name == name)
    }

    /// Resolves the working root for a Conversation: its own override when present, otherwise
    /// [`Self::default_root`].
    pub fn root_path(&self, override_root: Option<&str>) -> PathBuf {
        override_root.map_or_else(|| self.default_root.clone(), PathBuf::from)
    }

    /// The policy for storing and showing tool outputs: the configured large-output threshold
    /// with the default preview size.
    pub fn tool_output_policy(&self) -> ToolOutputPolicy {
        ToolOutputPolicy::new(self.large_output_bytes, DEFAULT_OUTPUT_PREVIEW_BYTES)
    }
}

/// Returns a short factual description of the configured shell for the system prompt.
pub fn describe_shell(shell: &ShellChoice) -> String {
    match shell {
        ShellChoice::Auto => "auto (bash when available, otherwise PowerShell)".to_owned(),
        ShellChoice::Bash => "bash".to_owned(),
        ShellChoice::PowerShell => "PowerShell".to_owned(),
        ShellChoice::Program(program) => format!("{program} -c"),
    }
}

/// Returns the path as a lossy string, for storing in object state and tool requests.
pub fn path_to_string(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_have_the_documented_limits() {
        let config = RuntimeConfig::new("archive-dir", "root-dir").expect("config");
        assert_eq!(config.max_children, 8);
        assert_eq!(config.max_steps, 200);
        assert_eq!(config.max_hand_seconds, 600);
        assert_eq!(config.max_hand_calls_per_step, 8);
        assert_eq!(config.transient_retries, 5);
        assert_eq!(config.plugins, vec!["builtin".to_owned()]);
        assert_eq!(config.permissions.default_verdict(), Verdict::Ask);
        assert_eq!(config.default_root, PathBuf::from("root-dir"));
        assert_eq!(config.archive_dir, PathBuf::from("archive-dir"));
        assert_eq!(config.large_output_bytes, DEFAULT_LARGE_OUTPUT_THRESHOLD);
        assert_eq!(config.instructions, None);
        assert_eq!(config.ask_timeout, None);
        assert_eq!(config.ask_on_timeout, TimeoutAnswer::Reject);
        assert_eq!(config.hand_timeout_answer, TimeoutAnswer::Reject);
    }

    #[test]
    fn tool_output_policy_uses_the_configured_threshold_and_default_preview() {
        let mut config = RuntimeConfig::new("archive-dir", "root-dir").expect("config");
        config.large_output_bytes = 4096;
        let policy = config.tool_output_policy();
        assert_eq!(policy.large_output_threshold(), 4096);
        assert_eq!(policy.preview_bytes(), DEFAULT_OUTPUT_PREVIEW_BYTES);
    }

    #[test]
    fn for_tests_allows_everything_and_installs_one_model() {
        let config = RuntimeConfig::for_tests("a", "r", "scripted").expect("config");
        assert_eq!(config.permissions.default_verdict(), Verdict::Auto);
        assert_eq!(config.default_model, "scripted");
        assert_eq!(config.models.len(), 1);
        assert_eq!(config.models[0].name, "scripted");
        assert!(config.model_config("scripted").is_some());
        assert!(config.model_config("missing").is_none());
    }

    #[test]
    fn root_path_uses_override_when_present() {
        let config = RuntimeConfig::new("a", "default-root").expect("config");
        assert_eq!(config.root_path(None), PathBuf::from("default-root"));
        assert_eq!(config.root_path(Some("other")), PathBuf::from("other"));
    }

    #[test]
    fn shell_description_is_factual() {
        assert_eq!(describe_shell(&ShellChoice::Bash), "bash");
        assert_eq!(describe_shell(&ShellChoice::PowerShell), "PowerShell");
        assert_eq!(
            describe_shell(&ShellChoice::Program("sh".to_owned())),
            "sh -c"
        );
        assert!(describe_shell(&ShellChoice::Auto).contains("bash"));
    }
}
