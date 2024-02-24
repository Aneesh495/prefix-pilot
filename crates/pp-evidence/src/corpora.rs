use pp_types::{sha256_hex, InputMode, LanguageTag, Result};
use pp_vault::CorpusDocument;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorpusManifest {
    pub schema_version: String,
    pub frozen_split_policy: String,
    pub split_cutoff_epoch_sec: u64,
    pub total_documents: usize,
    pub train_authors: Vec<String>,
    pub dev_authors: Vec<String>,
    pub test_authors: Vec<String>,
    pub documents_sha256: String,
    pub documents: Vec<CorpusDocument>,
}

/// Builds the frozen, permission-cleared corpus across prose, repetitive forms,
/// code comments, multilingual edits, adversarial partial tokens, and domain
/// styles with strict author + timestamp split boundaries (`train` < `dev` < `test`).
pub fn build_frozen_corpus_manifest() -> CorpusManifest {
    let mut docs = Vec::new();
    let mut idx = 0usize;

    let mut push_doc = |author: &str,
                          split: &str,
                          ts: u64,
                          mode: InputMode,
                          lang: LanguageTag,
                          text: &str| {
        idx += 1;
        docs.push(CorpusDocument {
            doc_id: format!("pp_doc_{:03}", idx),
            author_id: author.to_string(),
            license: "CC0-1.0 / Project-Authored Synthetic Fixture".to_string(),
            permission_cleared: true,
            mode,
            language: lang,
            timestamp_epoch_sec: ts,
            split: split.to_string(),
            text: text.to_string(),
        });
    };

    // --- TRAIN SPLIT (authors A1..A4, timestamps 1_700_000_000..1_700_100_000) ---
    let train_entries: &[(&str, u64, InputMode, LanguageTag, &str)] = &[
        ("author_a1", 1_700_001_000, InputMode::Prose, LanguageTag::English,
         "The local autocomplete engine validates every configuration version before mutating editor state and tracks grapheme offsets cleanly."),
        ("author_a1", 1_700_002_000, InputMode::Prose, LanguageTag::English,
         "When a writer jumps midword or selects a span, pending prediction generations are cancelled before reaching the screen."),
        ("author_a1", 1_700_003_000, InputMode::Prose, LanguageTag::English,
         "Measured keystroke savings only count explicitly accepted completions and subtract credit if the user immediately presses undo."),
        ("author_a2", 1_700_010_000, InputMode::Technical, LanguageTag::English,
         "Incremental prefix KV caching aligns incoming subword tokens against the cached prefix and recomputes only the modified suffix."),
        ("author_a2", 1_700_011_000, InputMode::Technical, LanguageTag::English,
         "Bounded prediction caches respect explicit byte limits and evict stale entries using deterministic scope-aware keys."),
        ("author_a2", 1_700_012_000, InputMode::Technical, LanguageTag::English,
         "Wait budget cutoffs return fast radix trie and n-gram candidates whenever neural decoding approaches the latency deadline."),
        ("author_a3", 1_700_020_000, InputMode::Code, LanguageTag::English,
         "// Validate config schema version and initialize incremental buffer with grapheme boundary safety.\nfn apply_edit_delta(buffer: &mut IncrementalBuffer, delta: EditDelta) -> Result<()>\nlet next_cursor = offset_index.snap_utf16_floor(utf16_pos);"),
        ("author_a3", 1_700_021_000, InputMode::Code, LanguageTag::English,
         "// Recompute suffix KV entries only when the longest common prefix diverges.\nfn forward_incremental(&self, tokens: &[usize], cache: &mut IncrementalKvCache) -> Result<Logits>\nlet prediction_batch = engine.predict()?;"),
        ("author_a3", 1_700_022_000, InputMode::Code, LanguageTag::English,
         "// Suppress inline ghost text during active IME composition or password fields.\nif context.is_prediction_blocked() { return Ok(PredictionBatch::suppressed()); }"),
        ("author_a4", 1_700_030_000, InputMode::EmailForm, LanguageTag::English,
         "Subject: Weekly Release Verification Summary\nEnvironment: local-mac-aarch64\nStatus: verified\nNotes: Please confirm the SHA-256 manifest before publishing the release tag."),
        ("author_a4", 1_700_031_000, InputMode::EmailForm, LanguageTag::English,
         "Subject: Deployment Readiness Checklist\nEnvironment: staging-cluster-west\nStatus: approved\nNotes: Please confirm the configuration migration and rollback procedure before Friday."),
        ("author_a4", 1_700_032_000, InputMode::Multilingual, LanguageTag::French,
         "Bonjour, veuillez confirmer la configuration du clavier et la normalisation Unicode dans le module d'autocompletion."),
        ("author_a4", 1_700_033_000, InputMode::Multilingual, LanguageTag::Spanish,
         "Hola, el sistema de autocompletado verifica la segmentacion de grafemas y protege los campos privados."),
        ("author_a4", 1_700_034_000, InputMode::Multilingual, LanguageTag::German,
         "Die lokale Eingabehilfe prueft jedes Graphem und verwaltet das persoenliche Lexikon getrennt nach Herkunft."),
        ("author_a4", 1_700_035_000, InputMode::Multilingual, LanguageTag::Japanese,
         "\u{65E5}\u{672C}\u{8A9E} \u{306E} \u{5909}\u{63DB} \u{4E2D} \u{306F} \u{4E88}\u{6E2C} \u{3092} \u{6291}\u{5236} \u{3057}\u{307E}\u{3059}"),
        ("author_a4", 1_700_036_000, InputMode::Multilingual, LanguageTag::Korean,
         "\u{D55C}\u{AE00} \u{C785}\u{B825} \u{C870}\u{D569} \u{C911}\u{C5D0}\u{B294} \u{C790}\u{B3D9}\u{C644}\u{C131} \u{D45C}\u{C2DC}\u{B97C} \u{C911}\u{B2E8}\u{D569}\u{B2C8}\u{B2E4}"),
        ("author_a4", 1_700_037_000, InputMode::Multilingual, LanguageTag::Arabic,
         "\u{0645}\u{0631}\u{062D}\u{0628}\u{0627} \u{064A}\u{062D}\u{0627}\u{0641}\u{0638} \u{0627}\u{0644}\u{0645}\u{062D}\u{0631}\u{0631} \u{0639}\u{0644}\u{0649} \u{062E}\u{0635}\u{0648}\u{0635}\u{064A}\u{0629} \u{0627}\u{0644}\u{062D}\u{0642}\u{0648}\u{0644}"),
    ];
    for &(a, ts, m, l, t) in train_entries {
        push_doc(a, "train", ts, m, l, t);
    }

    // --- DEV SPLIT (author B1, timestamps 1_700_200_000..1_700_250_000) ---
    let dev_entries: &[(&str, u64, InputMode, LanguageTag, &str)] = &[
        ("author_b1", 1_700_201_000, InputMode::Prose, LanguageTag::English,
         "During rapid typing, stale predictions from earlier buffer versions are cancelled before the renderer displays ghost text."),
        ("author_b1", 1_700_202_000, InputMode::Code, LanguageTag::English,
         "// Ensure personal vault entries remain strictly isolated by origin scope.\nfn query_scope(&self, ctx: &FieldContext, prefix: &str) -> Vec<VaultHit>"),
        ("author_b1", 1_700_203_000, InputMode::EmailForm, LanguageTag::English,
         "Subject: Configuration Audit Report\nEnvironment: local-sandbox\nStatus: verified\nNotes: Please confirm the checksum manifest and acceptance evidence."),
        ("author_b1", 1_700_204_000, InputMode::Multilingual, LanguageTag::French,
         "Veuillez verifier la normalisation des accents et le cache incremental dans l'editeur."),
    ];
    for &(a, ts, m, l, t) in dev_entries {
        push_doc(a, "dev", ts, m, l, t);
    }

    // --- TEST SPLIT (unseen authors C1..C3, timestamps >= 1_700_300_000) ---
    let test_entries: &[(&str, u64, InputMode, LanguageTag, &str)] = &[
        ("author_c1", 1_700_301_000, InputMode::Prose, LanguageTag::English,
         "The editor records every insert, cursor jump, and completion acceptance so keystroke savings can be verified independently."),
        ("author_c1", 1_700_302_000, InputMode::Technical, LanguageTag::English,
         "Incremental prefix KV caching limits recomputation to modified suffix tokens while keeping bounded memory usage."),
        ("author_c2", 1_700_310_000, InputMode::Code, LanguageTag::English,
         "// Cancel superseded generations before committing autocomplete candidates.\nfn accept_candidate(&mut self, batch_id: &str, candidate_id: &str) -> Result<AttributionRecord>"),
        ("author_c2", 1_700_311_000, InputMode::EmailForm, LanguageTag::English,
         "Subject: Monthly Incident Postmortem\nEnvironment: production-eu\nStatus: resolved\nNotes: Please confirm the rollback checklist and telemetry summary."),
        ("author_c3", 1_700_320_000, InputMode::Multilingual, LanguageTag::French,
         "Bonjour, la normalisation Unicode preserve exactement la position du curseur dans l'editeur."),
        ("author_c3", 1_700_321_000, InputMode::Multilingual, LanguageTag::Spanish,
         "Hola, el modulo de prediccion cancela sugerencias obsoletas tras cada salto del cursor."),
        ("author_c3", 1_700_322_000, InputMode::Multilingual, LanguageTag::German,
         "Die Verifikation lehnt manipulierte Protokolle auch bei neu berechneten Pruefsummen ab."),
    ];
    for &(a, ts, m, l, t) in test_entries {
        push_doc(a, "test", ts, m, l, t);
    }

    let bytes = serde_json::to_vec(&docs).unwrap_or_default();
    let documents_sha256 = sha256_hex(&bytes);

    CorpusManifest {
        schema_version: "prefix-pilot.corpus.v1".to_string(),
        frozen_split_policy: "disjoint_author_and_chronological_cutoff".to_string(),
        split_cutoff_epoch_sec: 1_700_200_000,
        total_documents: docs.len(),
        train_authors: vec![
            "author_a1".into(),
            "author_a2".into(),
            "author_a3".into(),
            "author_a4".into(),
        ],
        dev_authors: vec!["author_b1".into()],
        test_authors: vec!["author_c1".into(), "author_c2".into(), "author_c3".into()],
        documents_sha256,
        documents: docs,
    }
}

pub fn save_corpus_manifest(manifest: &CorpusManifest, out_dir: &Path) -> Result<String> {
    fs::create_dir_all(out_dir)?;
    let path = out_dir.join("corpus_manifest.json");
    let json = serde_json::to_vec_pretty(manifest)?;
    let hash = sha256_hex(&json);
    fs::write(path, json)?;
    Ok(hash)
}

pub fn load_corpus_manifest(dir: &Path) -> Result<CorpusManifest> {
    let bytes = fs::read(dir.join("corpus_manifest.json"))?;
    let manifest: CorpusManifest = serde_json::from_slice(&bytes)?;
    Ok(manifest)
}
