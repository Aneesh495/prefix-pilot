use pp_types::{InputMode, LanguageTag};
use pp_vault::CorpusDocument;

/// Extended multilingual, SQL/Python/TypeScript code, and adversarial partial-token
/// fixtures supporting deep G05 evaluations without mixing private workspace text.
pub fn extended_multilingual_and_code_fixtures() -> Vec<CorpusDocument> {
    let items: &[(&str, &str, u64, InputMode, LanguageTag, &str)] = &[
        ("mx_01", "author_a7", 1_700_050_000, InputMode::Code, LanguageTag::English,
         "def validate_grapheme_offsets(buffer: IncrementalBuffer, utf16_pos: int) -> int:\n    return buffer.snap_utf16_floor(utf16_pos)"),
        ("mx_02", "author_a7", 1_700_051_000, InputMode::Code, LanguageTag::English,
         "export async function acceptCompletion(batchId: string, candidateId: string): Promise<EditorSnapshot> { return postJson('/api/accept', { batchId, candidateId }); }"),
        ("mx_03", "author_a7", 1_700_052_000, InputMode::Technical, LanguageTag::English,
         "SELECT origin_scope, COUNT(*) FROM vault_entries WHERE decayed_weight >= 0.05 GROUP BY origin_scope;"),
        ("mx_04", "author_a8", 1_700_053_000, InputMode::Multilingual, LanguageTag::German,
         "Die inkrementelle Prefix-Suche reduziert die Latenz bei grossen Dokumenten deutlich."),
        ("mx_05", "author_a8", 1_700_054_000, InputMode::Multilingual, LanguageTag::Japanese,
         "変換中の未確定文字列に対してはインライン補完を表示しません。"),
        ("mx_06", "author_a8", 1_700_055_000, InputMode::Multilingual, LanguageTag::Korean,
         "개인 사전 항목은 출처 범위별로 격리되어 선택적으로 삭제할 수 있습니다."),
        ("mx_07", "author_c5", 1_700_340_000, InputMode::Multilingual, LanguageTag::French,
         "La suppression selective retire uniquement les termes choisis sans affecter les autres contextes."),
        ("mx_08", "author_c5", 1_700_341_000, InputMode::Code, LanguageTag::English,
         "pub fn compute_lcp_tokens(cached: &[usize], incoming: &[usize]) -> usize { cached.iter().zip(incoming).take_while(|(a, b)| a == b).count() }"),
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
