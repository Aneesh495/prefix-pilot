use crate::http::ServerState;
use pp_engine::{KeystrokeEffortModel, SnippetCatalog};
use pp_neural::probe_transformer_attention;
use serde::Serialize;
use tiny_http::{Header, Response, StatusCode};

#[derive(Debug, Serialize)]
struct ProbeApiResp {
    layer_entropies: Vec<f32>,
    top_attended_tokens: Vec<pp_neural::TokenSaliency>,
}

/// Handles auxiliary studio endpoints: snippets, attention probe, and motor-effort report.
pub fn handle_workspace_extension_route(
    path: &str,
    st: &mut ServerState,
) -> Option<Response<std::io::Cursor<Vec<u8>>>> {
    match path {
        "/api/snippets" => {
            let cat = SnippetCatalog::new();
            let list = cat.all_for_mode(st.engine.context.mode);
            Some(json_resp(200, &list))
        }
        "/api/attention/probe" => {
            let left = st.engine.buffer.left_context_window(64);
            let toks = st.engine.tokenizer.encode_with_tags(
                &left,
                st.engine.context.mode,
                st.engine.context.language,
                st.engine.fluency.config.max_seq_len,
            );
            let labels: Vec<String> = toks
                .iter()
                .map(|&tid| {
                    let b = st.engine.tokenizer.token_bytes(tid);
                    if b.is_empty() {
                        format!("<{}>", tid)
                    } else {
                        String::from_utf8_lossy(b).to_string()
                    }
                })
                .collect();
            let probe = probe_transformer_attention(&st.engine.fluency, &toks, &labels);
            Some(json_resp(
                200,
                &ProbeApiResp {
                    layer_entropies: probe.layer_entropies,
                    top_attended_tokens: probe.top_attended_tokens,
                },
            ))
        }
        "/api/motor/report" => {
            let trace = st.engine.export_trace();
            let sum = trace.reported_summary.as_ref();
            let model = KeystrokeEffortModel::default();
            let rep = model.evaluate_trace(
                &trace.events,
                sum.map(|s| s.attributions.as_slice()).unwrap_or(&[]),
                sum.map(|s| s.manual_graphemes_typed).unwrap_or(0),
            );
            Some(json_resp(200, &rep))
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
