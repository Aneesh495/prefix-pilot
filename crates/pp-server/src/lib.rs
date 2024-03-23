pub mod desktop_bridge;
pub mod desktop_client;
pub mod http;

pub use desktop_bridge::{
    DesktopBridgeHandler, DesktopRequest, DesktopResponse, DESKTOP_PROTOCOL_VERSION,
};
pub use desktop_client::{run_desktop_conformance_suite, DesktopConformanceReport};
pub use http::run_http_server;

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
    }
}
