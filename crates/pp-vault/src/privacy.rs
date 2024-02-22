use pp_types::{ErrorCode, FieldContext, PrefixPilotError, PrivacyPolicy, Result};
use serde::{Deserialize, Serialize};

/// Evaluates field-level and user-level privacy invariants before every
/// prediction read or personal-lexicon write.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrivacyGuard {
    policy: PrivacyPolicy,
    suppressed_predictions: u64,
    blocked_writes: u64,
}

impl PrivacyGuard {
    pub fn new(policy: PrivacyPolicy) -> Self {
        Self {
            policy,
            suppressed_predictions: 0,
            blocked_writes: 0,
        }
    }

    pub fn policy(&self) -> &PrivacyPolicy {
        &self.policy
    }

    pub fn check_prediction_allowed(&mut self, ctx: &FieldContext) -> Result<()> {
        if !self.policy.enforce_field_suppression && !ctx.private_mode {
            return Ok(());
        }
        if ctx.is_password || ctx.is_hidden || ctx.autocomplete_off {
            self.suppressed_predictions += 1;
            return Err(PrefixPilotError::new(
                ErrorCode::HiddenInputBlocked,
                format!(
                    "prediction suppressed on hidden/password/autocomplete-off field '{}'",
                    ctx.field_id
                ),
            ));
        }
        if ctx.private_mode {
            self.suppressed_predictions += 1;
            return Err(PrefixPilotError::new(
                ErrorCode::PrivateFieldBlocked,
                format!(
                    "prediction suppressed because private_mode is active for scope '{}'",
                    ctx.origin_scope
                ),
            ));
        }
        Ok(())
    }

    pub fn can_learn(&mut self, ctx: &FieldContext) -> bool {
        if ctx.is_prediction_blocked() {
            self.blocked_writes += 1;
            return false;
        }
        if self.policy.require_explicit_opt_in && !ctx.allow_personal_learning {
            self.blocked_writes += 1;
            return false;
        }
        true
    }

    pub fn suppressed_predictions(&self) -> u64 {
        self.suppressed_predictions
    }

    pub fn blocked_writes(&self) -> u64 {
        self.blocked_writes
    }
}
