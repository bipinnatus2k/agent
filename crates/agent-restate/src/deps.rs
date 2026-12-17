//! Shared dependencies injected into the Restate services.
//!
//! [`Deps`] is cheap to clone: it holds `Arc`s to the configuration, the archive, the model
//! provider, the plugin registry and the built-in tool catalogs. One `Deps` is created by the
//! CLI and passed as `Arc<Deps>` to [`crate::endpoint`].

use std::collections::HashMap;
use std::sync::Arc;

use agent_archive::Archive;
use agent_model::{GenaiConfig, GenaiModel, Model, ToolDefinition};
use agent_plugin::{Registry, ResolvedPlugins, Tool, ToolKind};
use agent_tools::{BrainTool, BuiltinPlugin, builtin_brain_tools, builtin_tools};

use crate::config::{ModelConfig, RuntimeConfig};

/// Seam that turns a model configuration name into a [`Model`].
///
/// The runtime asks for a model by name (the [`RuntimeConfig::default_model`]). Production code
/// uses [`GenaiModelProvider`]; tests use [`FixedModelProvider`] with a
/// [`agent_model::ScriptedModel`].
pub trait ModelProvider: Send + Sync {
    /// Returns the model configured under `name`.
    ///
    /// # Errors
    ///
    /// Returns a human-readable message when no model exists for `name` or its configuration is
    /// unusable (for example a missing API-key environment variable).
    fn model(&self, name: &str) -> Result<Arc<dyn Model>, String>;
}

/// A [`ModelProvider`] that builds a `genai` adapter from the runtime configuration.
#[derive(Debug, Clone)]
pub struct GenaiModelProvider {
    configs: HashMap<String, ModelConfig>,
}

impl GenaiModelProvider {
    /// Builds the provider from the named model configurations in `config`.
    pub fn from_config(config: &RuntimeConfig) -> Self {
        let configs = config
            .models
            .iter()
            .map(|model| (model.name.clone(), model.clone()))
            .collect();
        Self { configs }
    }
}

impl ModelProvider for GenaiModelProvider {
    fn model(&self, name: &str) -> Result<Arc<dyn Model>, String> {
        let Some(config) = self.configs.get(name) else {
            return Err(format!("no model configuration named `{name}`"));
        };
        let mut genai_config =
            GenaiConfig::new(config.model_name.clone(), config.api_key_env.clone());
        if let Some(base_url) = &config.base_url {
            genai_config = genai_config.with_base_url(base_url.clone());
        }
        GenaiModel::new(genai_config)
            .map(|model| Arc::new(model) as Arc<dyn Model>)
            .map_err(|error| error.to_string())
    }
}

/// A [`ModelProvider`] that hands out fixed model objects, for tests.
///
/// [`FixedModelProvider::new`] answers every model name with one model; [`Self::with_model`]
/// gives a name its own model, and [`Self::from_models`] only answers configured names.
#[derive(Clone)]
pub struct FixedModelProvider {
    models: HashMap<String, Arc<dyn Model>>,
    fallback: Option<Arc<dyn Model>>,
}

impl FixedModelProvider {
    /// Creates a provider that returns `model` for any requested name.
    pub fn new(model: Arc<dyn Model>) -> Self {
        Self {
            models: HashMap::new(),
            fallback: Some(model),
        }
    }

    /// Creates a provider that answers only the given names.
    pub fn from_models(models: HashMap<String, Arc<dyn Model>>) -> Self {
        Self {
            models,
            fallback: None,
        }
    }

    /// Registers a model under a specific name, taking precedence over the fallback.
    pub fn with_model(mut self, name: impl Into<String>, model: Arc<dyn Model>) -> Self {
        self.models.insert(name.into(), model);
        self
    }
}

impl ModelProvider for FixedModelProvider {
    fn model(&self, name: &str) -> Result<Arc<dyn Model>, String> {
        self.models
            .get(name)
            .cloned()
            .or_else(|| self.fallback.clone())
            .ok_or_else(|| format!("no fixed model configured for `{name}`"))
    }
}

/// Shared runtime dependencies, injected into the Restate services.
#[derive(Clone)]
pub struct Deps {
    config: Arc<RuntimeConfig>,
    archive: Arc<Archive>,
    models: Arc<dyn ModelProvider>,
    registry: Arc<Registry>,
    builtin_tools: Arc<Vec<Arc<dyn Tool>>>,
    builtin_brain_tools: Arc<Vec<Box<dyn BrainTool>>>,
}

impl Deps {
    /// Creates the dependencies from a configuration, an opened archive and a model provider.
    ///
    /// The built-in plugin is installed in the plugin registry; tests that need custom hooks or
    /// prompt sections can install more plugins through [`Self::registry`] and select them in
    /// [`RuntimeConfig::plugins`].
    pub fn new(
        config: RuntimeConfig,
        archive: Arc<Archive>,
        models: Arc<dyn ModelProvider>,
    ) -> Self {
        let registry = Registry::new();
        registry.install(Arc::new(BuiltinPlugin));
        Self {
            config: Arc::new(config),
            archive,
            models,
            registry: Arc::new(registry),
            builtin_tools: Arc::new(builtin_tools()),
            builtin_brain_tools: Arc::new(builtin_brain_tools()),
        }
    }

    /// Returns the runtime configuration.
    pub fn config(&self) -> &RuntimeConfig {
        &self.config
    }

    /// Returns the archive.
    pub fn archive(&self) -> &Archive {
        &self.archive
    }

    /// Returns the model provider.
    pub fn models(&self) -> &dyn ModelProvider {
        self.models.as_ref()
    }

    /// Returns the plugin registry so the CLI or tests can install additional plugins.
    pub fn registry(&self) -> &Registry {
        &self.registry
    }

    /// Resolves the plugin names selected in the configuration.
    pub fn resolve_plugins(&self) -> ResolvedPlugins {
        self.registry.resolve(&self.config.plugins)
    }

    /// Returns the tool catalog: the built-in tools with resolved plugin tools overlaid by name.
    fn catalog(&self) -> Vec<Arc<dyn Tool>> {
        let mut tools = (*self.builtin_tools).clone();
        for tool in self.resolve_plugins().tools() {
            if let Some(index) = tools
                .iter()
                .position(|existing| existing.name() == tool.name())
            {
                tools[index] = tool;
            } else {
                tools.push(tool);
            }
        }
        tools
    }

    /// Looks up a Hand tool by name in the catalog. Brain tools are not returned here.
    pub fn hand_tool(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.catalog()
            .into_iter()
            .find(|tool| tool.kind() == ToolKind::Hand && tool.name() == name)
    }

    /// Looks up a built-in Brain tool by name.
    pub fn brain_tool(&self, name: &str) -> Option<&dyn BrainTool> {
        self.builtin_brain_tools
            .iter()
            .find(|tool| tool.tool().name() == name)
            .map(|tool| tool.as_ref())
    }

    /// Returns the `agent-model` tool definitions shown to the model.
    pub fn tool_definitions(&self) -> Vec<ToolDefinition> {
        self.catalog()
            .iter()
            .map(|tool| {
                ToolDefinition::new(tool.name(), tool.description(), tool.parameters_schema())
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_model::ScriptedModel;

    fn scripted() -> Arc<dyn Model> {
        Arc::new(ScriptedModel::new(Vec::new())) as Arc<dyn Model>
    }

    #[test]
    fn fixed_provider_answers_any_name_with_the_fallback() {
        let provider = FixedModelProvider::new(scripted());
        assert!(provider.model("anything").is_ok());
        assert!(provider.model("other").is_ok());
    }

    #[test]
    fn fixed_provider_from_models_answers_only_listed_names() {
        let mut models: HashMap<String, Arc<dyn Model>> = HashMap::new();
        models.insert("main".to_owned(), scripted());
        let provider = FixedModelProvider::from_models(models);
        assert!(provider.model("main").is_ok());
        assert!(provider.model("missing").is_err());
    }

    #[test]
    fn genai_provider_reports_unknown_model_names() {
        let config = RuntimeConfig::for_tests("archive", "root", "default").expect("config");
        let provider = GenaiModelProvider::from_config(&config);
        match provider.model("missing") {
            Err(error) => assert!(error.contains("missing")),
            Ok(_) => panic!("expected an unknown-model error"),
        }
    }

    #[test]
    fn deps_expose_builtin_catalog_and_plugins() {
        let dir =
            std::env::temp_dir().join(format!("agent-restate-deps-test-{}", std::process::id()));
        let archive = Arc::new(Archive::open(&dir).expect("archive"));
        let config = RuntimeConfig::for_tests(&dir, &dir, "test").expect("config");
        let deps = Deps::new(
            config,
            archive,
            Arc::new(FixedModelProvider::new(scripted())),
        );
        assert!(deps.hand_tool("shell").is_some());
        assert!(deps.hand_tool("read").is_some());
        assert!(deps.hand_tool("ask").is_none());
        assert!(deps.brain_tool("compact").is_some());
        assert!(deps.brain_tool("shell").is_none());
        let definitions = deps.tool_definitions();
        assert_eq!(definitions.len(), 11);
        assert!(definitions.iter().any(|tool| tool.name() == "shell"));
        let resolved = deps.resolve_plugins();
        assert!(resolved.missing().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
