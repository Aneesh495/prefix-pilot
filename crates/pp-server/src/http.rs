use pp_engine::{PrefixPilotEngine, TraceReplayer};
use pp_evidence::{
    build_frozen_corpus_manifest, run_portfolio_demo, seed_engine_from_train_split, CorpusManifest,
};
use pp_neural::TrainedBundle;
use pp_types::{
    EngineConfig, FieldContext, InputMode, LanguageTag, PredictionBatch, Result, StatusPayload,
    TraceSession, TraceSourceKind,
};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

#[derive(Debug, Serialize)]
pub struct EditorSnapshotDto {
    pub text: String,
    pub text_sha256: String,
    pub cursor_grapheme: usize,
    pub cursor_byte: usize,
    pub cursor_utf16: usize,
    pub grapheme_len: usize,
    pub selection_span: Option<(usize, usize)>,
    pub version_id: u64,
    pub generation_id: u64,
    pub ime_composing: bool,
    pub ime_preedit: Option<String>,
    pub context: FieldContext,
    pub credit_report: pp_types::KeystrokeCreditReport,
    pub telemetry: TelemetryDto,
    pub prediction: Option<PredictionBatch>,
}

#[derive(Debug, Serialize)]
pub struct TelemetryDto {
    pub total_predictions: u64,
    pub cache_hits: u64,
    pub cancelled_predictions: u64,
    pub suppressed_predictions: u64,
    pub neural_budget_cutoffs: u64,
    pub p50_latency_us: u64,
    pub p95_latency_us: u64,
    pub kv_reused_tokens: u64,
    pub kv_recomputed_tokens: u64,
    pub vault_entries: usize,
    pub vault_scopes: usize,
}

#[derive(Debug, Deserialize)]
struct EditReq {
    kind: String,
    text: Option<String>,
    left_graphemes: Option<usize>,
    right_graphemes: Option<usize>,
    target_grapheme: Option<usize>,
    anchor_grapheme: Option<usize>,
    focus_grapheme: Option<usize>,
    preedit: Option<String>,
    active_clause_idx: Option<usize>,
    delayed_ms: Option<u64>,
    predict: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct AcceptReq {
    batch_id: String,
    candidate_id: String,
    partial_tokens: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct RejectReq {
    batch_id: String,
    reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ModeReq {
    mode: InputMode,
    language: LanguageTag,
    origin_scope: Option<String>,
    private_mode: Option<bool>,
    is_password: Option<bool>,
    is_hidden: Option<bool>,
    allow_personal_learning: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct PurgeReq {
    origin_scope: Option<String>,
    term: Option<String>,
    purge_all: Option<bool>,
    hours_elapsed: Option<f64>,
}

pub struct ServerState {
    pub engine: PrefixPilotEngine,
    pub cfg: EngineConfig,
    pub corpus: CorpusManifest,
    pub bundle: Option<TrainedBundle>,
    pub last_batch: Option<PredictionBatch>,
}

impl ServerState {
    pub fn snapshot(&mut self) -> EditorSnapshotDto {
        let coord = self.engine.buffer.cursor_coord();
        let g_len = self.engine.buffer.grapheme_len();
        let credit = self.engine.credit_report();
        EditorSnapshotDto {
            text: self.engine.buffer.text().to_string(),
            text_sha256: self.engine.buffer.text_sha256(),
            cursor_grapheme: coord.grapheme,
            cursor_byte: coord.byte,
            cursor_utf16: coord.utf16,
            grapheme_len: g_len,
            selection_span: self.engine.buffer.selection_grapheme_span(),
            version_id: self.engine.buffer.version_id(),
            generation_id: self.engine.buffer.generation_id(),
            ime_composing: self.engine.ime.is_composing(),
            ime_preedit: self.engine.ime.preedit_text().map(str::to_string),
            context: self.engine.context.clone(),
            credit_report: credit,
            telemetry: TelemetryDto {
                total_predictions: self.engine.telemetry.total_predictions,
                cache_hits: self.engine.telemetry.cache_hits,
                cancelled_predictions: self.engine.telemetry.cancelled_predictions,
                suppressed_predictions: self.engine.telemetry.suppressed_predictions,
                neural_budget_cutoffs: self.engine.telemetry.neural_budget_cutoffs,
                p50_latency_us: self.engine.telemetry.p50_latency_us(),
                p95_latency_us: self.engine.telemetry.p95_latency_us(),
                kv_reused_tokens: self.engine.telemetry.kv_reused_tokens,
                kv_recomputed_tokens: self.engine.telemetry.kv_recomputed_tokens,
                vault_entries: self.engine.vault.total_entries(),
                vault_scopes: self.engine.vault.scope_count(),
            },
            prediction: self.last_batch.clone(),
        }
    }
}

pub fn run_http_server(
    cfg: EngineConfig,
    corpus: CorpusManifest,
    bundle: Option<TrainedBundle>,
    web_dist_dir: PathBuf,
    port: u16,
) -> Result<()> {
    let mut engine = PrefixPilotEngine::new(
        cfg.clone(),
        FieldContext::default(),
        "live_browser_session",
        TraceSourceKind::LiveBrowserUi,
    )?;
    seed_engine_from_train_split(&mut engine, &corpus, bundle.as_ref());
    let state = Arc::new(Mutex::new(ServerState {
        engine,
        cfg,
        corpus,
        bundle,
        last_batch: None,
    }));

    let addr = format!("127.0.0.1:{}", port);
    let server = Server::http(&addr)
        .map_err(|e| pp_types::PrefixPilotError::new(pp_types::ErrorCode::IoFailure, e.to_string()))?;
    println!("Prefix Pilot UI & API server listening at http://{}", addr);

    for mut req in server.incoming_requests() {
        let path = req.url().split('?').next().unwrap_or("/").to_string();
        let method = req.method().clone();

        if method == Method::Options {
            let resp = with_cors(Response::from_data(Vec::new()).with_status_code(StatusCode(204)));
            let _ = req.respond(resp);
            continue;
        }

        if path.starts_with("/api/") {
            let resp = handle_api(&method, &path, &mut req, &state);
            let _ = req.respond(with_cors(resp));
        } else {
            let resp = serve_static(&web_dist_dir, &path);
            let _ = req.respond(resp);
        }
    }
    Ok(())
}

fn handle_api(
    method: &Method,
    path: &str,
    req: &mut Request,
    state: &Arc<Mutex<ServerState>>,
) -> Response<std::io::Cursor<Vec<u8>>> {
    let mut body_str = String::new();
    if matches!(method, Method::Post | Method::Put) {
        let _ = req.as_reader().read_to_string(&mut body_str);
    }

    let mut st = state.lock().unwrap();

    match (method, path) {
        (&Method::Get, "/api/health") => json_ok(&StatusPayload::healthy("prefix-pilot server ready")),
        (&Method::Get, "/api/state") => json_ok(&st.snapshot()),
        (&Method::Post, "/api/reset") => {
            let mut engine = PrefixPilotEngine::new(
                st.cfg.clone(),
                FieldContext::default(),
                "live_browser_session",
                TraceSourceKind::LiveBrowserUi,
            )
            .unwrap();
            seed_engine_from_train_split(&mut engine, &st.corpus, st.bundle.as_ref());
            st.engine = engine;
            st.last_batch = None;
            json_ok(&st.snapshot())
        }
        (&Method::Post, "/api/edit") => {
            let parsed: std::result::Result<EditReq, _> = serde_json::from_str(&body_str);
            let edit = match parsed {
                Ok(e) => e,
                Err(e) => return json_err(400, &e.to_string()),
            };
            let op_res = match edit.kind.as_str() {
                "insert" => st.engine.apply_insert(edit.text.as_deref().unwrap_or("")),
                "delete" => st.engine.apply_delete(
                    edit.left_graphemes.unwrap_or(1),
                    edit.right_graphemes.unwrap_or(0),
                ),
                "cursor_jump" => st.engine.cursor_jump(edit.target_grapheme.unwrap_or(0)),
                "selection" => st.engine.set_selection(
                    edit.anchor_grapheme.unwrap_or(0),
                    edit.focus_grapheme.unwrap_or(0),
                ),
                "ime_start" => {
                    st.engine.ime_start(edit.preedit.as_deref().unwrap_or(""));
                    Ok(())
                }
                "ime_update" => {
                    st.engine.ime_update(
                        edit.preedit.as_deref().unwrap_or(""),
                        edit.active_clause_idx.unwrap_or(0),
                    );
                    Ok(())
                }
                "ime_commit" => st.engine.ime_commit(
                    edit.text.as_deref().unwrap_or(""),
                    edit.delayed_ms.unwrap_or(0),
                ),
                "ime_cancel" => {
                    st.engine.ime_cancel();
                    Ok(())
                }
                "undo" => st.engine.undo().map(|_| ()),
                "redo" => st.engine.redo().map(|_| ()),
                other => return json_err(400, &format!("unknown edit kind '{}'", other)),
            };
            if let Err(e) = op_res {
                return json_err(400, &e.message);
            }
            if edit.predict.unwrap_or(true) {
                match st.engine.predict() {
                    Ok(batch) => st.last_batch = Some(batch),
                    Err(e) => return json_err(500, &e.message),
                }
            }
            json_ok(&st.snapshot())
        }
        (&Method::Post, "/api/predict") => match st.engine.predict() {
            Ok(batch) => {
                st.last_batch = Some(batch);
                json_ok(&st.snapshot())
            }
            Err(e) => json_err(500, &e.message),
        },
        (&Method::Post, "/api/accept") => {
            let parsed: std::result::Result<AcceptReq, _> = serde_json::from_str(&body_str);
            let acc = match parsed {
                Ok(a) => a,
                Err(e) => return json_err(400, &e.to_string()),
            };
            if let Err(e) =
                st.engine
                    .accept_candidate(&acc.batch_id, &acc.candidate_id, acc.partial_tokens)
            {
                return json_err(409, &e.message);
            }
            st.last_batch = st.engine.predict().ok();
            json_ok(&st.snapshot())
        }
        (&Method::Post, "/api/reject") => {
            let parsed: std::result::Result<RejectReq, _> = serde_json::from_str(&body_str);
            if let Ok(r) = parsed {
                st.engine
                    .reject_batch(&r.batch_id, r.reason.as_deref().unwrap_or("user_rejected"));
                st.last_batch = None;
            }
            json_ok(&st.snapshot())
        }
        (&Method::Post, "/api/mode") => {
            let parsed: std::result::Result<ModeReq, _> = serde_json::from_str(&body_str);
            let m = match parsed {
                Ok(v) => v,
                Err(e) => return json_err(400, &e.to_string()),
            };
            if let Some(scope) = m.origin_scope {
                st.engine.context.origin_scope = scope;
            }
            if let Some(allow) = m.allow_personal_learning {
                st.engine.context.allow_personal_learning = allow;
            }
            st.engine.switch_mode(m.mode, m.language);
            let priv_mode = m.private_mode.unwrap_or(st.engine.context.private_mode);
            let is_pwd = m.is_password.unwrap_or(st.engine.context.is_password);
            let is_hid = m.is_hidden.unwrap_or(st.engine.context.is_hidden);
            st.engine.toggle_privacy(priv_mode, is_pwd, is_hid);
            st.last_batch = st.engine.predict().ok();
            json_ok(&st.snapshot())
        }
        (&Method::Get, "/api/vault") => {
            let scope = st.engine.context.origin_scope.clone();
            let entries = st.engine.vault.scope_entries(&scope);
            json_ok(&serde_json::json!({
                "origin_scope": scope,
                "total_entries": st.engine.vault.total_entries(),
                "scope_count": st.engine.vault.scope_count(),
                "entries": entries,
            }))
        }
        (&Method::Post, "/api/vault/purge") => {
            let req_p: PurgeReq = serde_json::from_str(&body_str).unwrap_or(PurgeReq {
                origin_scope: None,
                term: None,
                purge_all: Some(false),
                hours_elapsed: None,
            });
            if let Some(hrs) = req_p.hours_elapsed {
                let pruned = st.engine.age_vault(hrs);
                return json_ok(&serde_json::json!({ "aged_pruned": pruned, "snapshot": st.snapshot() }));
            }
            let rep = st.engine.purge_vault(
                req_p.origin_scope.as_deref(),
                req_p.term.as_deref(),
                req_p.purge_all.unwrap_or(false),
            );
            json_ok(&serde_json::json!({ "purge": rep, "snapshot": st.snapshot() }))
        }
        (&Method::Get, "/api/trace") => {
            let trace = st.engine.export_trace();
            json_ok(&trace)
        }
        (&Method::Post, "/api/replay/verify") => {
            let trace: TraceSession = match serde_json::from_str(&body_str) {
                Ok(t) => t,
                Err(_) => st.engine.export_trace(),
            };
            match TraceReplayer::replay_and_verify(&trace, st.cfg.budget.max_document_bytes) {
                Ok(out) => json_ok(&out),
                Err(e) => json_err(400, &e.message),
            }
        }
        (&Method::Post, "/api/demo/run") => {
            let manifest = build_frozen_corpus_manifest();
            match run_portfolio_demo(&st.cfg, &manifest, st.bundle.as_ref(), "ui_demo_replay") {
                Ok(outcome) => json_ok(&outcome),
                Err(e) => json_err(500, &e.message),
            }
        }
        (&Method::Get, "/api/workloads") => {
            match pp_evidence::run_workload_suites(&st.cfg, &st.corpus, st.bundle.as_ref()) {
                Ok(rep) => json_ok(&rep),
                Err(e) => json_err(500, &e.message),
            }
        }
        (&Method::Get, "/api/heap") => {
            match pp_evidence::audit_engine_heap(&mut st.engine) {
                Ok(rep) => json_ok(&rep),
                Err(e) => json_err(500, &e.message),
            }
        }
        (&Method::Get, "/api/desktop/conformance") => {
            match crate::desktop_client::run_desktop_conformance_suite(&st.cfg) {
                Ok(rep) => json_ok(&rep),
                Err(e) => json_err(500, &e.message),
            }
        }
        (&Method::Get, "/api/metrics") => {
            let payload = crate::metrics_endpoint::build_detailed_metrics(&st);
            json_ok(&payload)
        }
        _ => {
            let m_str = match method {
                Method::Get => "GET",
                Method::Post => "POST",
                Method::Put => "PUT",
                _ => "OTHER",
            };
            if let Some((status, ct, body_out)) =
                crate::sse::dispatch_extended_route(m_str, path, &body_str, &mut st)
            {
                let mut r = Response::from_data(body_out.into_bytes()).with_status_code(StatusCode(status));
                r.add_header(Header::from_bytes("Content-Type", ct.as_str()).unwrap());
                r
            } else if let Some(resp) =
                crate::batch_api::handle_batch_endpoint(path, &body_str, &mut st)
            {
                resp
            } else if let Some(resp) =
                crate::workspace_routes::handle_workspace_extension_route(path, &mut st)
            {
                resp
            } else {
                json_err(404, "unknown api endpoint")
            }
        }
    }
}

fn with_cors(mut resp: Response<std::io::Cursor<Vec<u8>>>) -> Response<std::io::Cursor<Vec<u8>>> {
    resp.add_header(Header::from_bytes("Access-Control-Allow-Origin", "*").unwrap());
    resp.add_header(
        Header::from_bytes("Access-Control-Allow-Methods", "GET, POST, OPTIONS").unwrap(),
    );
    resp.add_header(Header::from_bytes("Access-Control-Allow-Headers", "Content-Type").unwrap());
    resp
}

fn json_ok<T: Serialize>(payload: &T) -> Response<std::io::Cursor<Vec<u8>>> {
    let bytes = serde_json::to_vec(payload).unwrap_or_else(|_| b"{}".to_vec());
    let mut r = Response::from_data(bytes).with_status_code(StatusCode(200));
    r.add_header(Header::from_bytes("Content-Type", "application/json; charset=utf-8").unwrap());
    r
}

fn json_err(status: u16, msg: &str) -> Response<std::io::Cursor<Vec<u8>>> {
    let bytes = serde_json::to_vec(&serde_json::json!({ "ok": false, "error": msg })).unwrap();
    let mut r = Response::from_data(bytes).with_status_code(StatusCode(status));
    r.add_header(Header::from_bytes("Content-Type", "application/json; charset=utf-8").unwrap());
    r
}

fn serve_static(dist_dir: &Path, req_path: &str) -> Response<std::io::Cursor<Vec<u8>>> {
    let rel = req_path.trim_start_matches('/');
    let candidate = if rel.is_empty() {
        dist_dir.join("index.html")
    } else {
        dist_dir.join(rel)
    };
    let target = if candidate.is_file() {
        candidate
    } else {
        dist_dir.join("index.html")
    };
    if let Ok(bytes) = std::fs::read(&target) {
        let ct = match target.extension().and_then(|e| e.to_str()) {
            Some("html") => "text/html; charset=utf-8",
            Some("js") | Some("mjs") => "application/javascript; charset=utf-8",
            Some("css") => "text/css; charset=utf-8",
            Some("svg") => "image/svg+xml",
            Some("json") => "application/json",
            _ => "application/octet-stream",
        };
        let mut r = Response::from_data(bytes).with_status_code(StatusCode(200));
        r.add_header(Header::from_bytes("Content-Type", ct).unwrap());
        r
    } else {
        let msg = b"Prefix Pilot web UI bundle not built yet. Run `cd web && npm run build`.";
        Response::from_data(msg.to_vec()).with_status_code(StatusCode(200))
    }
}
