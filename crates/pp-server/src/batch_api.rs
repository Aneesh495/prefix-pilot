use crate::http::ServerState;
use pp_evidence::run_architecture_ablation;
use pp_neural::audit_tokenizer;
use pp_types::{InputMode, LanguageTag};
use pp_vault::{CorpusDocument, CorpusScrubber};
use serde::{Deserialize, Serialize};
use tiny_http::{Header, Response, StatusCode};

#[derive(Debug, Deserialize)]
pub struct IngestCorpusReq {
    pub doc_id: String,
    pub author_id: String,
    pub license: String,
    pub permission_cleared: bool,
    pub mode: InputMode,
    pub language: LanguageTag,
    pub text: String,
}

#[derive(Debug, Serialize)]
pub struct IngestCorpusResp {
    pub ok: bool,
    pub doc_id: String,
    pub scrubbed_findings: usize,
    pub corpus_docs_total: usize,
}

pub fn handle_batch_endpoint(
    path: &str,
    body_str: &str,
    st: &mut ServerState,
) -> Option<Response<std::io::Cursor<Vec<u8>>>> {
    match path {
        "/api/models/ablation" => {
            match run_architecture_ablation(&st.cfg, &st.corpus, 10) {
                Ok(rep) => Some(json_resp(200, &rep)),
                Err(e) => Some(json_err(500, &e.message)),
            }
        }
        "/api/tokenizer/audit" => {
            let samples: Vec<(&str, InputMode, LanguageTag)> = st
                .corpus
                .documents
                .iter()
                .take(10)
                .map(|d| (d.text.as_str(), d.mode, d.language))
                .collect();
            let rep = audit_tokenizer(&st.engine.tokenizer, &samples);
            Some(json_resp(200, &rep))
        }
        "/api/corpus/manifest" => Some(json_resp(200, &st.corpus)),
        "/api/corpus/ingest" => {
            let req: IngestCorpusReq = match serde_json::from_str(body_str) {
                Ok(r) => r,
                Err(e) => return Some(json_err(400, &e.to_string())),
            };
            if !req.permission_cleared {
                return Some(json_err(403, "corpus ingestion requires permission_cleared=true"));
            }
            let scrub = CorpusScrubber::scrub(&req.text);
            let doc = CorpusDocument {
                doc_id: req.doc_id.clone(),
                author_id: req.author_id,
                license: req.license,
                permission_cleared: true,
                mode: req.mode,
                language: req.language,
                timestamp_epoch_sec: 1_700_050_000,
                split: "user_local".into(),
                text: scrub.sanitized_text.clone(),
            };
            if let Err(e) = st.engine.corpus.ingest_document(doc) {
                return Some(json_err(400, &e.message));
            }
            for w in scrub.sanitized_text.split_whitespace() {
                let clean = w.trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
                if clean.len() >= 2 {
                    st.engine
                        .trie
                        .insert(clean, 2, 1_700_050_000, req.mode, req.language);
                }
            }
            Some(json_resp(
                200,
                &IngestCorpusResp {
                    ok: true,
                    doc_id: req.doc_id,
                    scrubbed_findings: scrub.findings.len(),
                    corpus_docs_total: st.engine.corpus.doc_count(),
                },
            ))
        }
        _ => None,
    }
}

fn json_resp<T: Serialize>(code: u16, payload: &T) -> Response<std::io::Cursor<Vec<u8>>> {
    let bytes = serde_json::to_vec(payload).unwrap_or_else(|_| b"{}".to_vec());
    let mut r = Response::from_data(bytes).with_status_code(StatusCode(code));
    r.add_header(Header::from_bytes("Content-Type", "application/json; charset=utf-8").unwrap());
    r
}

fn json_err(code: u16, msg: &str) -> Response<std::io::Cursor<Vec<u8>>> {
    json_resp(code, &serde_json::json!({ "ok": false, "error": msg }))
}
