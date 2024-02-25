use pp_engine::PrefixPilotEngine;
use pp_types::{
    EngineConfig, ErrorCode, FieldContext, InputMode, LanguageTag, PredictionBatch, Result,
    StatusPayload, TraceSourceKind,
};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, Write};
use std::os::unix::net::UnixListener;
use std::path::Path;

pub const DESKTOP_PROTOCOL_VERSION: &str = "pp.desktop.v1";

/// NDJSON RPC request for first-party desktop integration (macOS/Linux host).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum DesktopRequest {
    Handshake {
        protocol_version: String,
        client_app: String,
    },
    AttachField {
        origin_scope: String,
        field_id: String,
        is_password: bool,
        is_hidden: bool,
        autocomplete_off: bool,
        private_mode: bool,
        mode: InputMode,
        language: LanguageTag,
    },
    SyncInsert {
        text: String,
    },
    SyncDelete {
        left_graphemes: usize,
        right_graphemes: usize,
    },
    CursorJump {
        target_grapheme: usize,
    },
    ImeStart {
        preedit: String,
    },
    ImeCommit {
        committed_text: String,
        delayed_ms: u64,
    },
    RequestCompletion,
    Accept {
        batch_id: String,
        candidate_id: String,
        partial_tokens: Option<usize>,
    },
    FocusLost,
    PurgeScope {
        origin_scope: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DesktopResponse {
    HandshakeAck {
        protocol_version: String,
        capabilities: Vec<String>,
    },
    Prediction {
        batch: PredictionBatch,
    },
    Ack {
        status: StatusPayload,
        cursor_grapheme: usize,
        version_id: u64,
    },
    Error {
        status: StatusPayload,
    },
}

/// First-party desktop integration daemon handling NDJSON over stdio or Unix domain socket.
pub struct DesktopBridgeHandler {
    engine: PrefixPilotEngine,
}

impl DesktopBridgeHandler {
    pub fn new(cfg: EngineConfig) -> Result<Self> {
        let engine = PrefixPilotEngine::new(
            cfg,
            FieldContext::default(),
            "desktop_bridge_session",
            TraceSourceKind::DesktopBridge,
        )?;
        Ok(Self { engine })
    }

    pub fn engine_mut(&mut self) -> &mut PrefixPilotEngine {
        &mut self.engine
    }

    pub fn handle_request(&mut self, req: DesktopRequest) -> DesktopResponse {
        match req {
            DesktopRequest::Handshake {
                protocol_version, ..
            } => {
                if protocol_version != DESKTOP_PROTOCOL_VERSION {
                    return DesktopResponse::Error {
                        status: StatusPayload {
                            ok: false,
                            code: Some(ErrorCode::ConfigVersionUnsupported),
                            degraded: false,
                            message: format!(
                                "unsupported desktop protocol '{}', expected '{}'",
                                protocol_version, DESKTOP_PROTOCOL_VERSION
                            ),
                            detail: None,
                        },
                    };
                }
                DesktopResponse::HandshakeAck {
                    protocol_version: DESKTOP_PROTOCOL_VERSION.to_string(),
                    capabilities: vec![
                        "grapheme_safe_offsets".into(),
                        "ime_suppression".into(),
                        "private_field_suppression".into(),
                        "incremental_kv_cache".into(),
                        "scoped_vault_purge".into(),
                    ],
                }
            }
            DesktopRequest::AttachField {
                origin_scope,
                field_id,
                is_password,
                is_hidden,
                autocomplete_off,
                private_mode,
                mode,
                language,
            } => {
                self.engine.context = FieldContext {
                    origin_scope,
                    field_id,
                    is_password,
                    is_hidden,
                    autocomplete_off,
                    private_mode,
                    allow_personal_learning: !is_password && !is_hidden && !private_mode,
                    mode,
                    language,
                };
                self.engine.toggle_privacy(private_mode, is_password, is_hidden);
                DesktopResponse::Ack {
                    status: StatusPayload::healthy("field attached"),
                    cursor_grapheme: self.engine.buffer.cursor_grapheme(),
                    version_id: self.engine.buffer.version_id(),
                }
            }
            DesktopRequest::SyncInsert { text } => match self.engine.apply_insert(&text) {
                Ok(()) => DesktopResponse::Ack {
                    status: StatusPayload::healthy("inserted"),
                    cursor_grapheme: self.engine.buffer.cursor_grapheme(),
                    version_id: self.engine.buffer.version_id(),
                },
                Err(e) => DesktopResponse::Error {
                    status: e.to_status_payload(),
                },
            },
            DesktopRequest::SyncDelete {
                left_graphemes,
                right_graphemes,
            } => match self.engine.apply_delete(left_graphemes, right_graphemes) {
                Ok(()) => DesktopResponse::Ack {
                    status: StatusPayload::healthy("deleted"),
                    cursor_grapheme: self.engine.buffer.cursor_grapheme(),
                    version_id: self.engine.buffer.version_id(),
                },
                Err(e) => DesktopResponse::Error {
                    status: e.to_status_payload(),
                },
            },
            DesktopRequest::CursorJump { target_grapheme } => {
                match self.engine.cursor_jump(target_grapheme) {
                    Ok(()) => DesktopResponse::Ack {
                        status: StatusPayload::healthy("cursor moved"),
                        cursor_grapheme: self.engine.buffer.cursor_grapheme(),
                        version_id: self.engine.buffer.version_id(),
                    },
                    Err(e) => DesktopResponse::Error {
                        status: e.to_status_payload(),
                    },
                }
            }
            DesktopRequest::ImeStart { preedit } => {
                self.engine.ime_start(&preedit);
                DesktopResponse::Ack {
                    status: StatusPayload::healthy("ime composing"),
                    cursor_grapheme: self.engine.buffer.cursor_grapheme(),
                    version_id: self.engine.buffer.version_id(),
                }
            }
            DesktopRequest::ImeCommit {
                committed_text,
                delayed_ms,
            } => match self.engine.ime_commit(&committed_text, delayed_ms) {
                Ok(()) => DesktopResponse::Ack {
                    status: StatusPayload::healthy("ime committed"),
                    cursor_grapheme: self.engine.buffer.cursor_grapheme(),
                    version_id: self.engine.buffer.version_id(),
                },
                Err(e) => DesktopResponse::Error {
                    status: e.to_status_payload(),
                },
            },
            DesktopRequest::RequestCompletion => match self.engine.predict() {
                Ok(batch) => DesktopResponse::Prediction { batch },
                Err(e) => DesktopResponse::Error {
                    status: e.to_status_payload(),
                },
            },
            DesktopRequest::Accept {
                batch_id,
                candidate_id,
                partial_tokens,
            } => match self.engine.accept_candidate(&batch_id, &candidate_id, partial_tokens) {
                Ok(_) => DesktopResponse::Ack {
                    status: StatusPayload::healthy("accepted"),
                    cursor_grapheme: self.engine.buffer.cursor_grapheme(),
                    version_id: self.engine.buffer.version_id(),
                },
                Err(e) => DesktopResponse::Error {
                    status: e.to_status_payload(),
                },
            },
            DesktopRequest::FocusLost => {
                self.engine.ime_cancel();
                let next_gen = self.engine.buffer.generation_id() + 1;
                self.engine.cancel_registry.mark_superseded(next_gen);
                DesktopResponse::Ack {
                    status: StatusPayload::healthy("focus lost, predictions cancelled"),
                    cursor_grapheme: self.engine.buffer.cursor_grapheme(),
                    version_id: self.engine.buffer.version_id(),
                }
            }
            DesktopRequest::PurgeScope { origin_scope } => {
                let rep = self.engine.purge_vault(Some(&origin_scope), None, false);
                DesktopResponse::Ack {
                    status: StatusPayload::healthy(format!(
                        "purged {} entries from {}",
                        rep.entries_removed, origin_scope
                    )),
                    cursor_grapheme: self.engine.buffer.cursor_grapheme(),
                    version_id: self.engine.buffer.version_id(),
                }
            }
        }
    }

    /// Runs an interactive NDJSON stdio loop for native desktop helper integration.
    pub fn run_stdio(&mut self) -> Result<()> {
        let stdin = std::io::stdin();
        let stdout = std::io::stdout();
        let mut out = stdout.lock();
        for line in stdin.lock().lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let resp = match serde_json::from_str::<DesktopRequest>(&line) {
                Ok(req) => self.handle_request(req),
                Err(e) => DesktopResponse::Error {
                    status: StatusPayload {
                        ok: false,
                        code: Some(ErrorCode::TraceInvalid),
                        degraded: false,
                        message: format!("malformed desktop request: {}", e),
                        detail: None,
                    },
                },
            };
            let encoded = serde_json::to_string(&resp)?;
            writeln!(out, "{}", encoded)?;
            out.flush()?;
        }
        Ok(())
    }

    /// Runs a local Unix domain socket server for first-party desktop integration.
    pub fn run_unix_socket(&mut self, socket_path: &Path) -> Result<()> {
        if socket_path.exists() {
            let _ = std::fs::remove_file(socket_path);
        }
        let listener = UnixListener::bind(socket_path)?;
        for stream in listener.incoming() {
            match stream {
                Ok(stream) => {
                    let reader = std::io::BufReader::new(stream.try_clone()?);
                    let mut writer = stream;
                    for line in reader.lines() {
                        let line = match line {
                            Ok(l) => l,
                            Err(_) => break,
                        };
                        if line.trim().is_empty() {
                            continue;
                        }
                        let resp = match serde_json::from_str::<DesktopRequest>(&line) {
                            Ok(req) => self.handle_request(req),
                            Err(e) => DesktopResponse::Error {
                                status: StatusPayload {
                                    ok: false,
                                    code: Some(ErrorCode::TraceInvalid),
                                    degraded: false,
                                    message: e.to_string(),
                                    detail: None,
                                },
                            },
                        };
                        let encoded = serde_json::to_string(&resp)?;
                        writeln!(writer, "{}", encoded)?;
                        writer.flush()?;
                    }
                }
                Err(e) => {
                    return Err(e.into());
                }
            }
        }
        Ok(())
    }
}
