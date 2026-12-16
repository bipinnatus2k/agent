//! The "plugins only tighten" rule.

use agent_core::{Verdict, tighten_verdict};

use crate::HookVerdict;

/// Combines the Verdict the configuration rules give with the Verdict a plugin hook gives.
///
/// The result is the stricter of the two, using the order `Auto < Ask < Deny`; a plugin can never
/// loosen a rule. This delegates the comparison to [`tighten_verdict`] and fails closed, so an
/// [`Verdict::Unknown`] on either side produces [`Verdict::Deny`] rather than escaping as an
/// unknown value.
pub fn combine_verdicts(configured: Verdict, from_plugin: Verdict) -> Verdict {
    tighten_verdict(configured, from_plugin).fail_closed()
}

/// Turns a hook's [`HookVerdict`] into the Verdict it expresses, if any.
///
/// [`HookVerdict::Ask`] and [`HookVerdict::Deny`] express a permission decision, so they map to
/// [`Verdict::Ask`] and [`Verdict::Deny`]. [`HookVerdict::Continue`] means the hook has no
/// opinion. [`HookVerdict::Rewrite`] also has no opinion: it replaces the arguments, and the
/// runtime re-checks the rewritten call against the configured rules.
pub fn hook_verdict_to_verdict(verdict: &HookVerdict) -> Option<Verdict> {
    match verdict {
        HookVerdict::Continue | HookVerdict::Rewrite(_) => None,
        HookVerdict::Ask(_) => Some(Verdict::Ask),
        HookVerdict::Deny(_) => Some(Verdict::Deny),
    }
}
