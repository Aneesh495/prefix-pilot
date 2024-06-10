pub mod batch_api;
pub mod desktop_bridge;
pub mod desktop_client;
pub mod http;
pub mod macos_ax_bridge;
pub mod metrics_endpoint;
pub mod workspace_routes;

pub use desktop_bridge::{
    DesktopBridgeHandler, DesktopRequest, DesktopResponse, DESKTOP_PROTOCOL_VERSION,
};
pub use desktop_client::{run_desktop_conformance_suite, DesktopConformanceReport};
pub use http::run_http_server;
pub use macos_ax_bridge::{AxFieldSnapshot, AxPolicyDecision, MacOsAxAdapter};

#[cfg(test)]
mod tests {
    use super::*;
    use pp_types::{EngineConfig, InputMode, LanguageTag, WaitBudgetStatus};

    #[test]
    fn desktop_bridge_handshake_suppression_and_focus_loss() {
        let mut handler = DesktopBridgeHandler::new(EngineConfig::default()).unwrap();
        let ack = handler.handle_request(DesktopRequest::Handshake {
            protocol_version: DESKTOP_PROTOCOL_VERSION.to_string(),
            client_app: "notes_native".to_string(),
        });
        assert!(matches!(ack, DesktopResponse::HandshakeAck { .. }));

        // Attach password field -> completion must be suppressed
        handler.handle_request(DesktopRequest::AttachField {
            origin_scope: "com.apple.keychain".into(),
            field_id: "master_pwd".into(),
            is_password: true,
            is_hidden: false,
            autocomplete_off: true,
            private_mode: false,
            mode: InputMode::Prose,
            language: LanguageTag::English,
        });
        handler.handle_request(DesktopRequest::SyncInsert {
            text: "secret99".into(),
        });
        let resp = handler.handle_request(DesktopRequest::RequestCompletion);
        match resp {
            DesktopResponse::Prediction { batch } => {
                assert_eq!(
                    batch.budget_status,
                    WaitBudgetStatus::SuppressedPrivateOrHidden
                );
                assert!(batch.candidates.is_empty());
            }
            _ => panic!("expected prediction suppression response"),
        }

        // FocusLost cancels pending state cleanly
        let fl = handler.handle_request(DesktopRequest::FocusLost);
        assert!(matches!(fl, DesktopResponse::Ack { .. }));

        let conf = run_desktop_conformance_suite(&EngineConfig::default()).unwrap();
        assert!(conf.all_passed);

        let mut h2 = DesktopBridgeHandler::new(EngineConfig::default()).unwrap();
        let (dec, resp) = MacOsAxAdapter::dispatch_ax_snapshot(
            &mut h2,
            &AxFieldSnapshot {
                bundle_id: "com.apple.keychainaccess".into(),
                ax_role: "AXTextField".into(),
                ax_subrole: None,
                secure_event_input_enabled: false,
                field_title: "note".into(),
                visible_prefix: "sec".into(),
                selected_range_len: 0,
                ime_marked_range_len: 0,
            },
        );
        assert!(dec.is_password_or_secure);
        match resp {
            DesktopResponse::Prediction { batch } => assert!(batch.candidates.is_empty()),
            _ => panic!("expected suppressed prediction"),
        }
    }
}
