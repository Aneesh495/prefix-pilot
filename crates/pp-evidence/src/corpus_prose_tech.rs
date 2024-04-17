use pp_types::{InputMode, LanguageTag};
use pp_vault::CorpusDocument;

/// Extended permission-cleared evaluation fixtures covering adversarial partial
/// tokens, contextual style shifts, multilingual edits, and false-positive traps.
pub fn extended_permission_cleared_fixtures() -> Vec<CorpusDocument> {
    let items: &[(&str, &str, u64, InputMode, LanguageTag, &str)] = &[
        ("ext_01", "author_a5", 1_700_040_000, InputMode::Code, LanguageTag::English,
         "pub fn serialize_checkpoint(cp: &SessionCheckpoint) -> Result<Vec<u8>> { serde_json::to_vec_pretty(cp) }"),
        ("ext_02", "author_a5", 1_700_041_000, InputMode::Technical, LanguageTag::English,
         "Write-ahead log compaction replays verified journal entries into an atomic snapshot before truncating the log."),
        ("ext_03", "author_a6", 1_700_042_000, InputMode::EmailForm, LanguageTag::English,
         "Subject: Quarterly Architecture Review\nStatus: approved\nEnvironment: local-mac-aarch64\nNotes: Please confirm the SHA-256 manifest."),
        ("ext_04", "author_a6", 1_700_043_000, InputMode::Multilingual, LanguageTag::French,
         "L'editeur local verifie chaque curseur UTF-16 et respecte les champs prives."),
        ("ext_05", "author_a6", 1_700_044_000, InputMode::Multilingual, LanguageTag::Spanish,
         "La configuracion regional protege los datos personales dentro del almacenamiento local."),
        ("ext_06", "author_c4", 1_700_330_000, InputMode::Technical, LanguageTag::English,
         "Modified Kneser-Ney smoothing balances trigram continuation counts against character Transformer predictions."),
    ];

    items
        .iter()
        .map(|&(id, auth, ts, mode, lang, text)| CorpusDocument {
            doc_id: id.into(),
            author_id: auth.into(),
            license: "CC0-1.0 / Project-Authored Synthetic Fixture".into(),
            permission_cleared: true,
            mode,
            language: lang,
            timestamp_epoch_sec: ts,
            split: if ts >= 1_700_300_000 { "test" } else { "train" }.into(),
            text: text.into(),
        })
        .collect()
}
