use crate::desktop_bridge::{DesktopBridgeHandler, DesktopRequest, DesktopResponse};
use pp_types::{InputMode, LanguageTag};
use serde::{Deserialize, Serialize};

/// Snapshot of a focused native macOS/desktop accessibility text field
/// (`AXUIElement`) translated into Prefix Pilot's `DesktopRequest` protocol.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AxFieldSnapshot {
    pub bundle_id: String,
    pub ax_role: String,
    pub ax_subrole: Option<String>,
    pub secure_event_input_enabled: bool,
    pub field_title: String,
    pub visible_prefix: String,
    pub selected_range_len: usize,
    pub ime_marked_range_len: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AxPolicyDecision {
    pub origin_scope: String,
    pub is_password_or_secure: bool,
    pub suppress_reason: Option<String>,
    pub inferred_mode: InputMode,
}

/// First-party desktop adapter policy for macOS Accessibility (`AXTextField`,
/// `AXTextArea`, `AXSecureTextField`) and `IsSecureEventInputEnabled()` checks.
pub struct MacOsAxAdapter;

impl MacOsAxAdapter {
    pub fn evaluate_ax_field(snap: &AxFieldSnapshot) -> AxPolicyDecision {
        let denylisted_bundles = [
            "com.apple.keychainaccess",
            "com.agilebits.onepassword7",
            "com.1password.1password",
            "com.bitwarden.desktop",
            "com.apple.Terminal.sudo",
        ];
        let is_denylisted = denylisted_bundles
            .iter()
            .any(|b| snap.bundle_id.eq_ignore_ascii_case(b));
        let is_secure_role = snap.ax_role == "AXSecureTextField"
            || snap.ax_subrole.as_deref() == Some("AXSecureTextField");
        let is_password_or_secure =
            snap.secure_event_input_enabled || is_secure_role || is_denylisted;

        let suppress_reason = if snap.secure_event_input_enabled {
            Some("secure_event_input_enabled".into())
        } else if is_secure_role {
            Some("ax_secure_text_field".into())
        } else if is_denylisted {
            Some("credential_manager_bundle_blocked".into())
        } else if snap.selected_range_len > 0 {
            Some("active_non_empty_selection".into())
        } else if snap.ime_marked_range_len > 0 {
            Some("active_ime_marked_range".into())
        } else {
            None
        };

        let inferred_mode = if snap.bundle_id.contains("xcode")
            || snap.bundle_id.contains("vscode")
            || snap.bundle_id.contains("zed")
        {
            InputMode::Code
        } else if snap.bundle_id.contains("mail") {
            InputMode::EmailForm
        } else {
            InputMode::Prose
        };

        AxPolicyDecision {
            origin_scope: format!("desktop.macos.{}", snap.bundle_id),
            is_password_or_secure,
            suppress_reason,
            inferred_mode,
        }
    }

    /// Translates an `AxFieldSnapshot` into `AttachField` + optional `RequestCompletion`
    /// on a live `DesktopBridgeHandler`, guaranteeing secure fields never emit candidates.
    pub fn dispatch_ax_snapshot(
        handler: &mut DesktopBridgeHandler,
        snap: &AxFieldSnapshot,
    ) -> (AxPolicyDecision, DesktopResponse) {
        let decision = Self::evaluate_ax_field(snap);
        handler.handle_request(DesktopRequest::AttachField {
            origin_scope: decision.origin_scope.clone(),
            field_id: snap.field_title.clone(),
            is_password: decision.is_password_or_secure,
            is_hidden: snap.selected_range_len > 0,
            autocomplete_off: decision.is_password_or_secure,
            private_mode: decision.is_password_or_secure,
            mode: decision.inferred_mode,
            language: LanguageTag::English,
        });
        if snap.ime_marked_range_len > 0 {
            handler.handle_request(DesktopRequest::ImeStart {
                preedit: snap.visible_prefix.clone(),
            });
        } else if !snap.visible_prefix.is_empty() {
            handler.handle_request(DesktopRequest::SyncInsert {
                text: snap.visible_prefix.clone(),
            });
        }
        let resp = handler.handle_request(DesktopRequest::RequestCompletion);
        (decision, resp)
    }
}
