//! The Plugin trait: an installable bundle of Tools, prompt sections and Hooks.

use std::sync::Arc;

use crate::{Hook, PromptSection, Tool};

/// An installable bundle of Tools, prompt sections and Hooks.
///
/// A Conversation references Plugins by name. The [`Registry`](crate::Registry) maps those names
/// to plugin objects; this trait says what a plugin contributes. A plugin may contribute any
/// subset: the default methods return nothing.
///
/// The trait is object-safe, so the registry and the runtime hold `Arc<dyn Plugin>`.
pub trait Plugin: Send + Sync {
    /// The stable name a Conversation uses to select this plugin.
    ///
    /// Installing a plugin with the same name replaces the previous one in the Registry.
    fn name(&self) -> &str;

    /// The Tools this plugin contributes.
    ///
    /// A later plugin's Tool with the same name replaces an earlier one when a selection is
    /// resolved.
    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        Vec::new()
    }

    /// The prompt sections this plugin contributes; `slot` says where the runtime places the
    /// text.
    fn prompt_sections(&self) -> Vec<PromptSection> {
        Vec::new()
    }

    /// The hooks this plugin contributes. A plugin supplies a subset by returning only the
    /// [`Hook`] variants it needs.
    fn hooks(&self) -> Vec<Hook> {
        Vec::new()
    }
}
