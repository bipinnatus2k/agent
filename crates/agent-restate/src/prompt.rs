//! The system prompt: a short, factual description of the environment and limits.
//!
//! The prompt states facts only. It contains no behavioural advice ("plan first", "verify your
//! work") and no list of tool names; the tools are already described to the model through their
//! definitions.

use std::path::Path;

use agent_plugin::{PromptSection, PromptSlot};

use crate::config::{RuntimeConfig, describe_shell};

/// Builds the system prompt for a Conversation.
///
/// Plugin sections are placed in [`PromptSlot`] order: `Preamble` first, then `Instructions`,
/// then the runtime's environment facts, then any plugin `Environment` sections. The runtime's
/// own `instructions` text, when present and not blank, leads the `Instructions` slot before the
/// plugin sections. Empty sections are skipped and blocks are separated by a blank line.
pub fn system_prompt(config: &RuntimeConfig, root: &Path, sections: &[PromptSection]) -> String {
    let mut blocks: Vec<String> = Vec::new();
    for slot in [
        PromptSlot::Preamble,
        PromptSlot::Instructions,
        PromptSlot::Environment,
    ] {
        let mut texts = Vec::new();
        if slot == PromptSlot::Instructions
            && let Some(instructions) = config.instructions.as_deref()
        {
            let text = instructions.trim();
            if !text.is_empty() {
                texts.push(text);
            }
        }
        texts.extend(
            sections
                .iter()
                .filter(|section| section.slot == slot)
                .map(|section| section.text.trim())
                .filter(|text| !text.is_empty()),
        );
        if slot == PromptSlot::Environment {
            blocks.push(environment_block(config, root));
        }
        if !texts.is_empty() {
            blocks.push(texts.join("\n\n"));
        }
    }
    blocks.join("\n\n")
}

/// Renders the runtime's factual environment block.
fn environment_block(config: &RuntimeConfig, root: &Path) -> String {
    format!(
        "Environment:\n\
         - Operating system: {os}\n\
         - Shell: {shell}\n\
         - Working root: {root}\n\
         - Limits: at most {max_steps} steps per run, {max_children} children per conversation, \
         {max_hand_seconds} seconds per hand call, {max_hand_calls} hand tool calls per step.\n\
         - Context compaction is available as a tool: calling it replaces earlier context with a \
         summary.\n\
         - The user sees your text and your tool calls; answers to your questions come back to \
         you as tool results.",
        os = std::env::consts::OS,
        shell = describe_shell(&config.shell),
        root = root.display(),
        max_steps = config.max_steps,
        max_children = config.max_children,
        max_hand_seconds = config.max_hand_seconds,
        max_hand_calls = config.max_hand_calls_per_step,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_hand::ShellChoice;

    #[test]
    fn prompt_states_the_environment_facts() {
        let mut config = RuntimeConfig::new("archive", "root").expect("config");
        config.max_steps = 12;
        config.max_children = 3;
        config.max_hand_seconds = 45;
        config.max_hand_calls_per_step = 4;
        config.shell = ShellChoice::Bash;
        let prompt = system_prompt(&config, Path::new("/work/space"), &[]);

        assert!(prompt.contains(&format!("Operating system: {}", std::env::consts::OS)));
        assert!(prompt.contains("Shell: bash"));
        assert!(prompt.contains("Working root: /work/space"));
        assert!(prompt.contains("at most 12 steps per run"));
        assert!(prompt.contains("3 children per conversation"));
        assert!(prompt.contains("45 seconds per hand call"));
        assert!(prompt.contains("4 hand tool calls per step"));
        assert!(prompt.contains("Context compaction is available as a tool"));
        assert!(prompt.contains("The user sees your text and your tool calls"));
        assert!(prompt.contains("answers to your questions come back to you as tool results"));
    }

    #[test]
    fn prompt_does_not_contain_behavioural_nudges_or_tool_lists() {
        let config = RuntimeConfig::new("archive", "root").expect("config");
        let prompt = system_prompt(&config, Path::new("."), &[]);
        let lowercase = prompt.to_ascii_lowercase();
        for forbidden in [
            "plan first",
            "verify your work",
            "`shell`",
            "`read`",
            "`write`",
            "`edit`",
            "`spawn`",
            "`send`",
            "`stop`",
            "`wait`",
            "`ask`",
            "`compact`",
            "`status`",
        ] {
            assert!(
                !lowercase.contains(forbidden),
                "prompt should not mention `{forbidden}`: {prompt}"
            );
        }
    }

    #[test]
    fn plugin_sections_follow_slot_order() {
        let config = RuntimeConfig::new("archive", "root").expect("config");
        let sections = vec![
            PromptSection::new(PromptSlot::Environment, "PLUGIN-ENV"),
            PromptSection::new(PromptSlot::Instructions, "PLUGIN-INS"),
            PromptSection::new(PromptSlot::Preamble, "PLUGIN-PRE"),
            PromptSection::new(PromptSlot::Instructions, "  "),
        ];
        let prompt = system_prompt(&config, Path::new("."), &sections);
        let preamble = prompt.find("PLUGIN-PRE").expect("preamble present");
        let instructions = prompt.find("PLUGIN-INS").expect("instructions present");
        let environment_facts = prompt.find("Environment:").expect("environment present");
        let environment_plugin = prompt.find("PLUGIN-ENV").expect("plugin env present");
        assert!(preamble < instructions);
        assert!(instructions < environment_facts);
        assert!(environment_facts < environment_plugin);
    }

    #[test]
    fn runtime_instructions_lead_the_instructions_slot_before_plugin_sections() {
        let mut config = RuntimeConfig::new("archive", "root").expect("config");
        config.instructions = Some("  AGENT-INSTRUCTIONS  ".to_owned());
        let sections = vec![
            PromptSection::new(PromptSlot::Instructions, "PLUGIN-INS"),
            PromptSection::new(PromptSlot::Preamble, "PLUGIN-PRE"),
        ];
        let prompt = system_prompt(&config, Path::new("."), &sections);
        let preamble = prompt.find("PLUGIN-PRE").expect("preamble present");
        let own = prompt
            .find("AGENT-INSTRUCTIONS")
            .expect("instructions present");
        let plugin = prompt
            .find("PLUGIN-INS")
            .expect("plugin instructions present");
        let environment = prompt.find("Environment:").expect("environment present");
        assert!(preamble < own);
        assert!(own < plugin);
        assert!(plugin < environment);
        assert!(
            !prompt.contains("  AGENT-INSTRUCTIONS  "),
            "the instructions text is trimmed: {prompt}"
        );
    }

    #[test]
    fn blank_runtime_instructions_are_skipped() {
        let mut config = RuntimeConfig::new("archive", "root").expect("config");
        let without = system_prompt(&config, Path::new("."), &[]);
        config.instructions = Some("   \n\t ".to_owned());
        let with_blank = system_prompt(&config, Path::new("."), &[]);
        assert_eq!(without, with_blank);
    }
}
