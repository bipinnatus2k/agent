//! The thread-safe Registry of installed Plugins and the per-selection resolution.

use std::collections::HashSet;
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use crate::{Hook, Plugin, PromptSection, Tool};

/// The installed Plugins, safe to share as `&Registry`.
///
/// Installation order is kept: a plugin that is replaced in place stays where it was, and a new
/// plugin is appended. [`Registry::resolve`] turns selected names into owned plugin objects, so
/// the registry's lock is never held by code that uses a resolution.
#[derive(Default)]
pub struct Registry {
    plugins: RwLock<Vec<Arc<dyn Plugin>>>,
}

impl Registry {
    /// Creates an empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Installs a plugin. A plugin with the same name replaces the earlier one in place.
    ///
    /// A resolution made before this call keeps the plugin object it already resolved; new work
    /// resolves again and sees the replacement.
    pub fn install(&self, plugin: Arc<dyn Plugin>) {
        let name = plugin.name().to_owned();
        let mut plugins = self.write_plugins();
        if let Some(slot) = plugins
            .iter_mut()
            .find(|existing| existing.name() == name.as_str())
        {
            *slot = plugin;
        } else {
            plugins.push(plugin);
        }
    }

    /// Removes the plugin with this name, if it is installed.
    ///
    /// Existing resolutions keep the plugin object they already hold.
    pub fn uninstall(&self, name: &str) {
        self.write_plugins()
            .retain(|existing| existing.name() != name);
    }

    /// Returns the plugin with this name, if it is installed.
    pub fn get(&self, name: &str) -> Option<Arc<dyn Plugin>> {
        self.read_plugins()
            .iter()
            .find(|plugin| plugin.name() == name)
            .map(Arc::clone)
    }

    /// Returns the installed plugin names in installation order.
    pub fn names(&self) -> Vec<String> {
        self.read_plugins()
            .iter()
            .map(|plugin| plugin.name().to_owned())
            .collect()
    }

    /// Resolves the names a Conversation selects into plugins, in the order given.
    ///
    /// A name that is not installed is skipped and reported in
    /// [`ResolvedPlugins::missing`]. A name selected more than once is resolved once, at its first
    /// position, so its hooks do not run twice.
    ///
    /// The returned [`ResolvedPlugins`] owns its `Arc`s: replacing or uninstalling plugins later
    /// does not change this resolution.
    pub fn resolve(&self, names: &[String]) -> ResolvedPlugins {
        let mut plugins = Vec::new();
        let mut missing = Vec::new();
        let mut seen = HashSet::new();
        {
            let installed = self.read_plugins();
            for name in names {
                if !seen.insert(name.clone()) {
                    continue;
                }
                match installed
                    .iter()
                    .find(|plugin| plugin.name() == name.as_str())
                {
                    Some(plugin) => plugins.push(Arc::clone(plugin)),
                    None => missing.push(name.clone()),
                }
            }
        }
        ResolvedPlugins { plugins, missing }
    }

    fn read_plugins(&self) -> RwLockReadGuard<'_, Vec<Arc<dyn Plugin>>> {
        self.plugins
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn write_plugins(&self) -> RwLockWriteGuard<'_, Vec<Arc<dyn Plugin>>> {
        self.plugins
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// The plugins one selection resolved into, plus the names that were not installed.
///
/// A resolution is an owned snapshot. Code that already holds one keeps working with the plugins
/// it resolved even if the [`Registry`] is changed afterwards; this is the hot-reload rule.
pub struct ResolvedPlugins {
    plugins: Vec<Arc<dyn Plugin>>,
    missing: Vec<String>,
}

impl ResolvedPlugins {
    /// Returns the selected plugins' Tools.
    ///
    /// Tools come in plugin order; when a later plugin contributes a Tool with the same name, it
    /// replaces the earlier one at the earlier position.
    pub fn tools(&self) -> Vec<Arc<dyn Tool>> {
        let mut tools: Vec<Arc<dyn Tool>> = Vec::new();
        for plugin in &self.plugins {
            for tool in plugin.tools() {
                let name = tool.name().to_owned();
                if let Some(index) = tools
                    .iter()
                    .position(|existing| existing.name() == name.as_str())
                {
                    tools[index] = tool;
                } else {
                    tools.push(tool);
                }
            }
        }
        tools
    }

    /// Returns the selected plugins' hooks in plugin order.
    pub fn hooks(&self) -> Vec<Hook> {
        self.plugins
            .iter()
            .flat_map(|plugin| plugin.hooks())
            .collect()
    }

    /// Returns the selected plugins' prompt sections in plugin order.
    pub fn prompt_sections(&self) -> Vec<PromptSection> {
        self.plugins
            .iter()
            .flat_map(|plugin| plugin.prompt_sections())
            .collect()
    }

    /// Returns the requested names that were not installed, in request order.
    pub fn missing(&self) -> &[String] {
        &self.missing
    }
}
