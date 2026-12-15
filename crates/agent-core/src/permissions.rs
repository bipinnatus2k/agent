//! Verdict rules and Plugin hooks that can only tighten permissions.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// An error raised while constructing permission rules.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RuleError {
    /// A rule pattern is empty.
    #[error("rule patterns cannot be empty")]
    EmptyPattern,
    /// A pattern is defined more than once.
    #[error("duplicate rule pattern `{0}`")]
    DuplicatePattern(String),
}

/// Permission verdict ordered from least to most restrictive.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Auto,
    Ask,
    Deny,
    #[serde(other)]
    Unknown,
}

/// A single glob rule mapping a pattern to a Verdict.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PermissionRule {
    pattern: String,
    verdict: Verdict,
}
impl PermissionRule {
    /// Creates a glob rule; `*` matches any sequence and `?` one character.
    pub fn new(pattern: impl Into<String>, verdict: Verdict) -> Result<Self, RuleError> {
        let pattern = pattern.into();
        if pattern.is_empty() {
            return Err(RuleError::EmptyPattern);
        }
        Ok(Self { pattern, verdict })
    }
    /// Returns the glob pattern.
    pub fn pattern(&self) -> &str {
        &self.pattern
    }
    /// Returns the Verdict assigned to the pattern.
    pub fn verdict(&self) -> Verdict {
        self.verdict
    }
}

/// Ordered permission rules with a fallback Verdict.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct RuleSet {
    rules: Vec<PermissionRule>,
    default: Verdict,
}
impl RuleSet {
    /// Creates a ruleset and rejects duplicate patterns.
    pub fn new(rules: Vec<PermissionRule>, default: Verdict) -> Result<Self, RuleError> {
        for (index, rule) in rules.iter().enumerate() {
            if rules[..index]
                .iter()
                .any(|prior| prior.pattern == rule.pattern)
            {
                return Err(RuleError::DuplicatePattern(rule.pattern.clone()));
            }
        }
        Ok(Self { rules, default })
    }
    /// Returns the configured rules.
    pub fn rules(&self) -> &[PermissionRule] {
        &self.rules
    }
    /// Returns the fallback Verdict.
    pub fn default_verdict(&self) -> Verdict {
        self.default
    }
    /// Resolves a tool/action name by longest and then most-literal matching pattern.
    pub fn verdict_for(&self, action: &str) -> Verdict {
        self.rules
            .iter()
            .filter(|rule| glob_matches(&rule.pattern, action))
            .max_by_key(|rule| {
                (
                    literal_count(&rule.pattern),
                    usize::MAX - wildcard_count(&rule.pattern),
                )
            })
            .map_or(self.default, |rule| rule.verdict)
            .fail_closed()
    }
}

impl Verdict {
    /// Treats forward-compatible unknown Verdict values as deny.
    pub fn fail_closed(self) -> Self {
        if self == Self::Unknown {
            Self::Deny
        } else {
            self
        }
    }
}

/// Combines a base Verdict with a Plugin Verdict without permitting loosening.
pub fn tighten_verdict(base: Verdict, plugin: Verdict) -> Verdict {
    fn restriction(verdict: Verdict) -> u8 {
        match verdict {
            Verdict::Auto => 0,
            Verdict::Ask => 1,
            Verdict::Deny | Verdict::Unknown => 2,
        }
    }
    if restriction(base) >= restriction(plugin) {
        base
    } else {
        plugin
    }
}

fn wildcard_count(pattern: &str) -> usize {
    pattern
        .chars()
        .filter(|character| matches!(character, '*' | '?'))
        .count()
}
fn literal_count(pattern: &str) -> usize {
    pattern
        .chars()
        .filter(|character| !matches!(character, '*' | '?'))
        .count()
}

fn glob_matches(pattern: &str, value: &str) -> bool {
    let pattern: Vec<char> = pattern.chars().collect();
    let value: Vec<char> = value.chars().collect();
    let width = value.len() + 1;
    let mut reachable = vec![false; (pattern.len() + 1) * width];
    reachable[0] = true;
    for (pattern_index, token) in pattern.iter().enumerate() {
        for value_index in 0..=value.len() {
            if !reachable[pattern_index * width + value_index] {
                continue;
            }
            if *token == '*' {
                reachable[(pattern_index + 1) * width + value_index] = true;
                if value_index < value.len() {
                    reachable[pattern_index * width + value_index + 1] = true;
                }
            } else if value_index < value.len() && (*token == '?' || *token == value[value_index]) {
                reachable[(pattern_index + 1) * width + value_index + 1] = true;
            }
        }
    }
    reachable[pattern.len() * width + value.len()]
}
