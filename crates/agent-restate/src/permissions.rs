//! Permission decisions for Hand tool calls.
//!
//! The configured [`RuleSet`](agent_core::RuleSet) supplies the base Verdict for an action string
//! `"<tool> <primary argument>"`. A read-only shell command that would otherwise ask is allowed
//! automatically (the check is a convenience, never a way to loosen a `Deny`). Plugin
//! `before_tool` hooks run in order and may only tighten the Verdict, deny with a reason, ask a
//! question or rewrite the arguments; a rewrite is re-checked against the rules.

use agent_core::{RuleSet, ToolCallId, Verdict};
use agent_plugin::{Hook, HookVerdict, ToolCallRequest, combine_verdicts};

use crate::config::RuntimeConfig;

/// The final decision for one Hand tool call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PermissionDecision {
    /// The final Verdict.
    pub verdict: Verdict,
    /// The arguments JSON to run with; differs from the input when a hook rewrote it.
    pub arguments: String,
    /// The reason shown to the model when `verdict` is `Deny`.
    pub deny_reason: Option<String>,
    /// The question shown to the human when `verdict` is `Ask`.
    pub ask_question: Option<String>,
}

/// Extracts the primary argument used to build the action string for a tool call.
///
/// `shell` uses its `command` argument; `read`, `write` and `edit` use their `path` argument.
/// When the arguments are not valid JSON or the expected field is absent or not a string, the raw
/// arguments string is used so no rule is accidentally skipped.
pub fn primary_argument(tool_name: &str, arguments: &str) -> String {
    let field = match tool_name {
        "shell" => Some("command"),
        "read" | "write" | "edit" => Some("path"),
        _ => None,
    };
    let Some(field) = field else {
        return arguments.to_owned();
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(arguments) else {
        return arguments.to_owned();
    };
    value
        .get(field)
        .and_then(serde_json::Value::as_str)
        .map_or_else(|| arguments.to_owned(), str::to_owned)
}

/// Builds the action string `"<tool> <primary argument>"` matched against permission rules.
pub fn action_string(tool_name: &str, arguments: &str) -> String {
    format!("{} {}", tool_name, primary_argument(tool_name, arguments))
}

/// Returns whether a shell command is considered read-only.
///
/// The built-in conservative scanner in `agent-hand` is always consulted; programs listed in
/// [`RuntimeConfig::readonly_commands`] are accepted as well when they are the first word of the
/// command line.
pub fn is_read_only_shell(config: &RuntimeConfig, command: &str) -> bool {
    if agent_hand::is_read_only_command_line(command) {
        return true;
    }
    let Some(program) = command.split_whitespace().next() else {
        return false;
    };
    config
        .readonly_commands
        .iter()
        .any(|allowed| allowed == program)
}

/// Computes the base Verdict from the configured rules, plus the read-only-shell convenience.
///
/// A read-only shell command can only turn `Ask` into `Auto`; it never turns `Deny` into
/// anything looser.
pub fn base_verdict(config: &RuntimeConfig, tool_name: &str, arguments: &str) -> Verdict {
    let action = action_string(tool_name, arguments);
    let verdict = rules_verdict(&config.permissions, &action).fail_closed();
    if tool_name == "shell"
        && verdict == Verdict::Ask
        && let Ok(value) = serde_json::from_str::<serde_json::Value>(arguments)
        && let Some(command) = value.get("command").and_then(serde_json::Value::as_str)
        && is_read_only_shell(config, command)
    {
        return Verdict::Auto;
    }
    verdict
}

fn rules_verdict(rules: &RuleSet, action: &str) -> Verdict {
    rules.verdict_for(action)
}

/// Evaluates the base rules and all `before_tool` hooks for one Hand tool call.
///
/// Hooks run in order with the current (possibly rewritten) arguments. A hook can only tighten
/// the Verdict; a `Rewrite` replaces the arguments and re-checks them against the configured rules
/// without forgetting any stricter Verdict already established.
pub fn evaluate_permission(
    config: &RuntimeConfig,
    call_id: &ToolCallId,
    tool_name: &str,
    arguments: &str,
    hooks: &[Hook],
) -> PermissionDecision {
    let mut verdict = base_verdict(config, tool_name, arguments);
    let mut current_arguments = arguments.to_owned();
    let mut deny_reason: Option<String> = None;
    let mut ask_question: Option<String> = None;

    for hook in hooks {
        let Hook::BeforeTool(handler) = hook else {
            continue;
        };
        let request = ToolCallRequest::new(
            call_id.clone(),
            tool_name.to_owned(),
            current_arguments.clone(),
        );
        match handler(&request) {
            HookVerdict::Continue => {}
            HookVerdict::Deny(reason) => {
                verdict = combine_verdicts(verdict, Verdict::Deny);
                if deny_reason.is_none() {
                    deny_reason = Some(reason);
                }
            }
            HookVerdict::Ask(question) => {
                verdict = combine_verdicts(verdict, Verdict::Ask);
                if ask_question.is_none() {
                    ask_question = Some(question);
                }
            }
            HookVerdict::Rewrite(rewritten) => {
                current_arguments = rewritten;
                let rewritten_verdict = base_verdict(config, tool_name, &current_arguments);
                verdict = combine_verdicts(verdict, rewritten_verdict);
            }
        }
    }

    let verdict = verdict.fail_closed();
    let deny_reason = if verdict == Verdict::Deny {
        Some(deny_reason.unwrap_or_else(|| "denied by permission rule".to_owned()))
    } else {
        None
    };
    let ask_question = if verdict == Verdict::Ask {
        Some(ask_question.unwrap_or_else(|| {
            format!("Allow `{tool_name}` with arguments `{current_arguments}`?")
        }))
    } else {
        None
    };
    PermissionDecision {
        verdict,
        arguments: current_arguments,
        deny_reason,
        ask_question,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::{PermissionRule, Verdict};
    use agent_plugin::Hook;

    fn call_id() -> ToolCallId {
        ToolCallId::new("call-1").expect("id")
    }

    fn ask_all_config() -> RuntimeConfig {
        let rules = RuleSet::new(Vec::new(), Verdict::Ask).expect("rules");
        RuntimeConfig::new("archive", "root")
            .expect("config")
            .with_permissions(rules)
    }

    #[test]
    fn action_string_uses_command_or_path() {
        assert_eq!(
            action_string("shell", r#"{"command":"cargo test","cwd":"x"}"#),
            "shell cargo test"
        );
        assert_eq!(
            action_string("read", r#"{"path":"notes.txt","start_line":1}"#),
            "read notes.txt"
        );
        assert_eq!(
            action_string("edit", r#"{"path":"src/lib.rs"}"#),
            "edit src/lib.rs"
        );
        assert_eq!(action_string("shell", "not json"), "shell not json");
        assert_eq!(
            action_string("shell", r#"{"cwd":"x"}"#),
            r#"shell {"cwd":"x"}"#
        );
        assert_eq!(action_string("custom", r#"{"a":1}"#), r#"custom {"a":1}"#);
    }

    #[test]
    fn specific_rule_wins_and_default_applies() {
        let rules = RuleSet::new(
            vec![
                PermissionRule::new("shell cargo *", Verdict::Auto).expect("rule"),
                PermissionRule::new("shell rm *", Verdict::Deny).expect("rule"),
            ],
            Verdict::Ask,
        )
        .expect("rules");
        let config = RuntimeConfig::new("archive", "root")
            .expect("config")
            .with_permissions(rules);
        assert_eq!(
            base_verdict(&config, "shell", r#"{"command":"cargo test"}"#),
            Verdict::Auto
        );
        assert_eq!(
            base_verdict(&config, "shell", r#"{"command":"rm -rf x"}"#),
            Verdict::Deny
        );
        assert_eq!(
            base_verdict(&config, "read", r#"{"path":"notes.txt"}"#),
            Verdict::Ask
        );
    }

    #[test]
    fn read_only_shell_turns_ask_into_auto_but_never_loosens_deny() {
        let config = ask_all_config();
        assert_eq!(
            base_verdict(&config, "shell", r#"{"command":"ls -la"}"#),
            Verdict::Auto
        );
        assert_eq!(
            base_verdict(&config, "shell", r#"{"command":"echo hi > out.txt"}"#),
            Verdict::Ask
        );

        let deny_rules = RuleSet::new(vec![], Verdict::Deny).expect("rules");
        let deny_config = config.clone().with_permissions(deny_rules);
        assert_eq!(
            base_verdict(&deny_config, "shell", r#"{"command":"ls"}"#),
            Verdict::Deny
        );
    }

    #[test]
    fn configured_readonly_commands_add_to_the_builtin_list() {
        let mut config = ask_all_config();
        config.readonly_commands = vec!["make".to_owned()];
        assert_eq!(
            base_verdict(&config, "shell", r#"{"command":"make check"}"#),
            Verdict::Auto
        );
        assert_eq!(
            base_verdict(&config, "shell", r#"{"command":"cargo test"}"#),
            Verdict::Ask
        );
    }

    #[test]
    fn hooks_can_only_tighten() {
        let config = ask_all_config();
        let deny_hook = Hook::before_tool(|_| HookVerdict::Deny("no way".to_owned()));
        let decision = evaluate_permission(
            &config,
            &call_id(),
            "shell",
            r#"{"command":"ls"}"#,
            &[deny_hook],
        );
        assert_eq!(decision.verdict, Verdict::Deny);
        assert_eq!(decision.deny_reason.as_deref(), Some("no way"));

        let allow_config = RuntimeConfig::for_tests("archive", "root", "m").expect("config");
        let ask_hook = Hook::before_tool(|_| HookVerdict::Ask("really?".to_owned()));
        let decision = evaluate_permission(
            &allow_config,
            &call_id(),
            "shell",
            r#"{"command":"rm -rf x"}"#,
            &[ask_hook],
        );
        assert_eq!(decision.verdict, Verdict::Ask);
        assert_eq!(decision.ask_question.as_deref(), Some("really?"));
    }

    #[test]
    fn default_ask_question_names_the_tool_and_arguments() {
        let config = ask_all_config();
        let decision = evaluate_permission(
            &config,
            &call_id(),
            "shell",
            r#"{"command":"rm -rf x"}"#,
            &[],
        );
        assert_eq!(decision.verdict, Verdict::Ask);
        assert_eq!(
            decision.ask_question.as_deref(),
            Some(r#"Allow `shell` with arguments `{"command":"rm -rf x"}`?"#)
        );
    }

    #[test]
    fn deny_defaults_to_a_generic_reason() {
        let rules = RuleSet::new(vec![], Verdict::Deny).expect("rules");
        let config = ask_all_config().with_permissions(rules);
        let decision = evaluate_permission(&config, &call_id(), "write", r#"{"path":"a"}"#, &[]);
        assert_eq!(decision.verdict, Verdict::Deny);
        assert_eq!(
            decision.deny_reason.as_deref(),
            Some("denied by permission rule")
        );
        assert_eq!(decision.ask_question, None);
    }

    #[test]
    fn rewrite_replaces_arguments_and_is_rechecked_without_loosening() {
        let rules = RuleSet::new(
            vec![
                PermissionRule::new("shell echo *", Verdict::Auto).expect("rule"),
                PermissionRule::new("shell rm *", Verdict::Deny).expect("rule"),
            ],
            Verdict::Ask,
        )
        .expect("rules");
        let config = RuntimeConfig::new("archive", "root")
            .expect("config")
            .with_permissions(rules);
        let rewrite =
            Hook::before_tool(|_| HookVerdict::Rewrite(r#"{"command":"rm -rf /"}"#.to_owned()));
        let decision = evaluate_permission(
            &config,
            &call_id(),
            "shell",
            r#"{"command":"echo hi"}"#,
            &[rewrite],
        );
        assert_eq!(decision.verdict, Verdict::Deny);
        assert_eq!(decision.arguments, r#"{"command":"rm -rf /"}"#);
    }

    #[test]
    fn hooks_run_in_order_with_rewritten_arguments() {
        let config = ask_all_config();
        let rewrite =
            Hook::before_tool(|_| HookVerdict::Rewrite(r#"{"command":"echo fixed"}"#.to_owned()));
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen_clone = std::sync::Arc::clone(&seen);
        let observe = Hook::before_tool(move |request| {
            seen_clone
                .lock()
                .expect("lock")
                .push(request.arguments.clone());
            HookVerdict::Continue
        });
        let decision = evaluate_permission(
            &config,
            &call_id(),
            "shell",
            r#"{"command":"echo original"}"#,
            &[rewrite, observe],
        );
        assert_eq!(decision.arguments, r#"{"command":"echo fixed"}"#);
        assert_eq!(
            *seen.lock().expect("lock"),
            vec![r#"{"command":"echo fixed"}"#.to_owned()]
        );
        // echo is read-only, so the rewritten command is auto; it never loosens below base Ask
        // only through the read-only rule, which recomputed base verdict also allows.
        assert_eq!(decision.verdict, Verdict::Auto);
    }
}
