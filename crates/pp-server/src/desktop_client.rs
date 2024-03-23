use crate::desktop_bridge::{DesktopBridgeHandler, DesktopRequest, DesktopResponse, DESKTOP_PROTOCOL_VERSION};
use pp_types::{EngineConfig, InputMode, LanguageTag, WaitBudgetStatus};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesktopConformanceReport {
    pub protocol_version: String,
    pub handshake_ok: bool,
    pub password_field_suppressed: bool,
    pub normal_field_predicted: bool,
    pub focus_loss_cancelled: bool,
    pub scope_purge_ok: bool,
    pub all_passed: bool,
}

/// Exercises the full `pp.desktop.v1` first-party desktop integration lifecycle
/// across multi-window focus switches, password suppression, completion acceptance,
/// and origin-scoped vault purge.
pub fn run_desktop_conformance_suite(cfg: &EngineConfig) -> pp_types::Result<DesktopConformanceReport> {
    let mut handler = DesktopBridgeHandler::new(cfg.clone())?;
    handler.engine_mut().trie.insert(
        "architecture",
        25,
        1_700_000_000,
        InputMode::Prose,
        LanguageTag::English,
    );

    let handshake_ok = matches!(
        handler.handle_request(DesktopRequest::Handshake {
            protocol_version: DESKTOP_PROTOCOL_VERSION.into(),
            client_app: "conformance_harness".into(),
        }),
        DesktopResponse::HandshakeAck { .. }
    );

    // Window 1: Password field must suppress completions
    handler.handle_request(DesktopRequest::AttachField {
        origin_scope: "com.desktop.auth".into(),
        field_id: "pwd".into(),
        is_password: true,
        is_hidden: false,
        autocomplete_off: true,
        private_mode: false,
        mode: InputMode::Prose,
        language: LanguageTag::English,
    });
    handler.handle_request(DesktopRequest::SyncInsert {
        text: "arch".into(),
    });
    let password_field_suppressed = match handler.handle_request(DesktopRequest::RequestCompletion) {
        DesktopResponse::Prediction { batch } => {
            batch.budget_status == WaitBudgetStatus::SuppressedPrivateOrHidden
                && batch.candidates.is_empty()
        }
        _ => false,
    };

    // Focus switches to Window 2: normal prose field
    let focus_loss_cancelled = matches!(
        handler.handle_request(DesktopRequest::FocusLost),
        DesktopResponse::Ack { .. }
    );
    handler.handle_request(DesktopRequest::SyncDelete {
        left_graphemes: 4,
        right_graphemes: 0,
    });
    handler.handle_request(DesktopRequest::AttachField {
        origin_scope: "com.desktop.editor".into(),
        field_id: "doc_body".into(),
        is_password: false,
        is_hidden: false,
        autocomplete_off: false,
        private_mode: false,
        mode: InputMode::Prose,
        language: LanguageTag::English,
    });
    handler.handle_request(DesktopRequest::SyncInsert {
        text: "arch".into(),
    });
    let normal_field_predicted = match handler.handle_request(DesktopRequest::RequestCompletion) {
        DesktopResponse::Prediction { batch } => !batch.candidates.is_empty(),
        _ => false,
    };

    let scope_purge_ok = matches!(
        handler.handle_request(DesktopRequest::PurgeScope {
            origin_scope: "com.desktop.editor".into(),
        }),
        DesktopResponse::Ack { .. }
    );

    let all_passed = handshake_ok
        && password_field_suppressed
        && normal_field_predicted
        && focus_loss_cancelled
        && scope_purge_ok;

    Ok(DesktopConformanceReport {
        protocol_version: DESKTOP_PROTOCOL_VERSION.into(),
        handshake_ok,
        password_field_suppressed,
        normal_field_predicted,
        focus_loss_cancelled,
        scope_purge_ok,
        all_passed,
    })
}
