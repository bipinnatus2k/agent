//! The plugin that bundles the built-in tools.

use std::sync::Arc;

use agent_plugin::{Plugin, Tool};

use crate::brain::{
    AskTool, BrainTool, CompactTool, SendTool, SpawnTool, StatusTool, StopTool, WaitTool,
};
use crate::hand::{EditTool, ReadTool, ShellTool, WriteTool};

/// The built-in tools, as one plugin named `builtin`.
///
/// Installing it gives a Conversation the four Hand tools (`shell`, `read`, `write`, `edit`) and
/// the seven Brain tools (`spawn`, `send`, `stop`, `status`, `wait`, `ask`, `compact`). The Brain
/// tools are also reachable through [`builtin_brain_tools`], which is how the runtime obtains
/// their [`BrainEffect`](crate::BrainEffect).
#[derive(Debug, Clone, Copy, Default)]
pub struct BuiltinPlugin;

impl Plugin for BuiltinPlugin {
    fn name(&self) -> &str {
        "builtin"
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        builtin_tools()
    }
}

/// Returns every built-in tool in its model-facing [`Tool`] view.
///
/// The tools are stateless, so calling this twice yields equivalent values. The Brain tools in
/// this list validate and return their model-facing response but do not expose their effect,
/// which is why [`builtin_brain_tools`] exists: the runtime pairs a call with the
/// [`BrainTool`] behind it to get the [`BrainEffect`](crate::BrainEffect).
pub fn builtin_tools() -> Vec<Arc<dyn Tool>> {
    vec![
        Arc::new(ShellTool),
        Arc::new(ReadTool),
        Arc::new(WriteTool),
        Arc::new(EditTool),
        Arc::new(SpawnTool),
        Arc::new(SendTool),
        Arc::new(StopTool),
        Arc::new(StatusTool),
        Arc::new(WaitTool),
        Arc::new(AskTool),
        Arc::new(CompactTool),
    ]
}

/// Returns the built-in Brain tools as [`BrainTool`]s.
///
/// The runtime calls [`BrainTool::execute_brain`] on the tool whose name matches a model's call to
/// get the [`BrainReply`](crate::BrainReply), which carries the effect the runtime must perform.
/// Every tool here also appears in [`builtin_tools`], so the model sees a single tool surface.
pub fn builtin_brain_tools() -> Vec<Box<dyn BrainTool>> {
    vec![
        Box::new(SpawnTool),
        Box::new(SendTool),
        Box::new(StopTool),
        Box::new(StatusTool),
        Box::new(WaitTool),
        Box::new(AskTool),
        Box::new(CompactTool),
    ]
}
