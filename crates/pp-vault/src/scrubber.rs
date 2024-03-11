use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScrubFinding {
    pub kind: String,
    pub offset_byte: usize,
    pub redacted_preview: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScrubOutcome {
    pub sanitized_text: String,
    pub findings: Vec<ScrubFinding>,
    pub had_secrets_or_pii: bool,
}

/// Scans user-supplied corpora before indexing to redact API keys, private key
/// headers, emails, SSN-like triples, and bearer tokens so sensitive strings
/// never enter the shared trie or corpus index.
pub struct CorpusScrubber;

impl CorpusScrubber {
    pub fn scrub(input: &str) -> ScrubOutcome {
        let mut findings = Vec::new();
        let mut out_tokens = Vec::new();
        let mut byte_cursor = 0usize;

        for chunk in input.split_inclusive(char::is_whitespace) {
            let trimmed = chunk.trim_end_matches(char::is_whitespace);
            let ws = &chunk[trimmed.len()..];

            if Self::looks_like_private_key_marker(trimmed) {
                findings.push(ScrubFinding {
                    kind: "private_key_material".into(),
                    offset_byte: byte_cursor,
                    redacted_preview: "[REDACTED_KEY]".into(),
                });
                out_tokens.push(format!("[REDACTED_KEY]{}", ws));
            } else if Self::looks_like_api_token(trimmed) {
                findings.push(ScrubFinding {
                    kind: "api_token".into(),
                    offset_byte: byte_cursor,
                    redacted_preview: "[REDACTED_TOKEN]".into(),
                });
                out_tokens.push(format!("[REDACTED_TOKEN]{}", ws));
            } else if Self::looks_like_email(trimmed) {
                findings.push(ScrubFinding {
                    kind: "email_address".into(),
                    offset_byte: byte_cursor,
                    redacted_preview: "[REDACTED_EMAIL]".into(),
                });
                out_tokens.push(format!("[REDACTED_EMAIL]{}", ws));
            } else if Self::looks_like_ssn(trimmed) {
                findings.push(ScrubFinding {
                    kind: "ssn_pattern".into(),
                    offset_byte: byte_cursor,
                    redacted_preview: "[REDACTED_ID]".into(),
                });
                out_tokens.push(format!("[REDACTED_ID]{}", ws));
            } else {
                out_tokens.push(chunk.to_string());
            }

            byte_cursor += chunk.len();
        }

        let sanitized_text = out_tokens.concat();
        let had = !findings.is_empty();
        ScrubOutcome {
            sanitized_text,
            findings,
            had_secrets_or_pii: had,
        }
    }

    fn looks_like_private_key_marker(tok: &str) -> bool {
        tok.contains("PRIVATE_KEY") || tok.starts_with("-----BEGIN")
    }

    fn looks_like_api_token(tok: &str) -> bool {
        let prefixes = ["sk-", "ghp_", "gho_", "AIza", "AKIA", "xoxb-"];
        prefixes.iter().any(|p| tok.starts_with(p)) && tok.len() >= 16
    }

    fn looks_like_email(tok: &str) -> bool {
        let clean = tok.trim_matches(|c: char| matches!(c, '<' | '>' | ',' | '.' | ';' | '"' | '\''));
        if let Some((local, domain)) = clean.split_once('@') {
            !local.is_empty()
                && domain.contains('.')
                && !domain.starts_with('.')
                && !domain.ends_with('.')
        } else {
            false
        }
    }

    fn looks_like_ssn(tok: &str) -> bool {
        let clean = tok.trim_matches(|c: char| matches!(c, ',' | '.' | ';'));
        let parts: Vec<&str> = clean.split('-').collect();
        parts.len() == 3
            && parts[0].len() == 3
            && parts[1].len() == 2
            && parts[2].len() == 4
            && parts.iter().all(|p| p.chars().all(|c| c.is_ascii_digit()))
    }
}
