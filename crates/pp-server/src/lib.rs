#![allow(unknown_lints, clippy::needless_range_loop, clippy::too_many_arguments, clippy::manual_is_multiple_of)]

pub mod batch_api;
pub mod desktop_bridge;
pub mod desktop_client;
pub mod health_diagnostics;
pub mod http;
pub mod macos_ax_bridge;
pub mod metrics_endpoint;
pub mod session_store;
pub mod sse;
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

        let mut st = crate::http::ServerState {
            engine: pp_engine::PrefixPilotEngine::new(
                EngineConfig::default(),
                pp_types::FieldContext::default(),
                "sse_route_test",
                pp_types::TraceSourceKind::LiveBrowserUi,
            )
            .unwrap(),
            cfg: EngineConfig::default(),
            corpus: pp_evidence::build_frozen_corpus_manifest(),
            bundle: None,
            last_batch: None,
        };
        assert!(sse::dispatch_extended_route("GET", "/api/undo-tree", "", &mut st).is_some());
        assert!(sse::dispatch_extended_route("GET", "/api/audit-ledger", "", &mut st).is_some());
        assert!(sse::dispatch_extended_route("GET", "/api/events", "", &mut st).is_some());
        let frame = sse::TelemetryStreamFrame::from_state(&st);
        assert!(frame.to_sse_wire_format().contains("event: telemetry_tick"));

        let mut reg = session_store::ClientSessionRegistry::new(8, 300);
        reg.touch("s1", "browser", 100);
        reg.touch("s2", "cli", 500);
        let ev = reg.evict_expired(550);
        assert_eq!(ev.expired_evicted, 1);
        assert_eq!(reg.len(), 1);

        let ddiag = health_diagnostics::run_deep_diagnostics(&st);
        assert!(ddiag.healthy, "deep diagnostics failed: {:?}", ddiag.checks);
    }
}
