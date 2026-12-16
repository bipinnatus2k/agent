//! The built-in plugin surface: names, kinds and argument schemas.

use agent_plugin::{Plugin, ToolKind};
use agent_tools::{BrainTool, BuiltinPlugin, builtin_brain_tools, builtin_tools};

/// The decided tool surface, in the order the plugin lists it.
const TOOL_NAMES: [&str; 11] = [
    "shell", "read", "write", "edit", "spawn", "send", "stop", "status", "wait", "ask", "compact",
];

/// The names that must never be built-in tools.
const ABSENT_NAMES: [&str; 4] = ["list", "search", "grep", "glob"];

#[test]
fn the_builtin_plugin_is_named_builtin() {
    assert_eq!(BuiltinPlugin.name(), "builtin");
}

#[test]
fn the_builtin_plugin_exposes_exactly_the_fixed_surface() {
    let names: Vec<String> = BuiltinPlugin
        .tools()
        .iter()
        .map(|tool| tool.name().to_owned())
        .collect();

    let mut sorted = names.clone();
    sorted.sort();
    let mut expected: Vec<String> = TOOL_NAMES.iter().map(|name| (*name).to_owned()).collect();
    expected.sort();
    assert_eq!(sorted, expected);

    for absent in ABSENT_NAMES {
        assert!(
            !names.iter().any(|name| name == absent),
            "`{absent}` must not be a built-in tool"
        );
    }
}

#[test]
fn builtin_tools_returns_each_tool_once() {
    let tools = builtin_tools();

    assert_eq!(tools.len(), TOOL_NAMES.len());
    for name in TOOL_NAMES {
        assert_eq!(
            tools.iter().filter(|tool| tool.name() == name).count(),
            1,
            "`{name}` appears once"
        );
    }
}

#[test]
fn the_brain_view_lists_the_seven_brain_tools() {
    let brain: Vec<Box<dyn BrainTool>> = builtin_brain_tools();
    let names: Vec<&str> = brain.iter().map(|tool| tool.tool().name()).collect();

    assert_eq!(
        names,
        ["spawn", "send", "stop", "status", "wait", "ask", "compact"]
    );

    let tools = builtin_tools();
    for brain_tool in &brain {
        let name = brain_tool.tool().name();
        assert_eq!(brain_tool.tool().kind(), ToolKind::Brain, "`{name}`");
        assert!(
            tools.iter().any(|tool| tool.name() == name),
            "`{name}` is also visible to the model"
        );
    }
}

#[test]
fn every_tool_kind_matches_where_it_acts() {
    for tool in builtin_tools() {
        let expected = match tool.name() {
            "shell" | "read" | "write" | "edit" => ToolKind::Hand,
            "spawn" | "send" | "stop" | "status" | "wait" | "ask" | "compact" => ToolKind::Brain,
            other => panic!("unexpected built-in tool `{other}`"),
        };

        assert_eq!(tool.kind(), expected, "`{}`", tool.name());
    }
}

#[test]
fn every_tool_has_a_description_and_an_object_schema() {
    for tool in builtin_tools() {
        assert!(
            !tool.description().is_empty(),
            "`{}` has no description",
            tool.name()
        );

        let schema = tool.parameters_schema();
        assert_eq!(schema["type"], "object", "`{}`", tool.name());
        let properties = schema
            .get("properties")
            .unwrap_or_else(|| panic!("`{}` has no properties", tool.name()));
        assert!(properties.is_object(), "`{}`", tool.name());
    }
}
