use pp_evidence::{
    build_frozen_corpus_manifest, extended_multilingual_and_code_fixtures,
    extended_permission_cleared_fixtures,
};
use pp_types::{InputMode, LanguageTag, Result};
use pp_vault::{NearDuplicateFilter, ShardedCorpusReader};
use std::path::Path;

pub fn execute_stream_corpus(file_path: &Path) -> Result<()> {
    let reader = ShardedCorpusReader::default();
    let (docs, stats) = reader.stream_file_into_shards(
        file_path,
        "cli_stream",
        "local_operator",
        "User-Supplied-Cleared",
        true,
        InputMode::Prose,
        LanguageTag::English,
        "train",
    )?;
    let mut dedup = NearDuplicateFilter::new(4);
    let mut unique_docs = 0usize;
    let mut duplicates = 0usize;
    for d in &docs {
        if dedup.check_and_register(&d.doc_id, &d.text).is_some() {
            duplicates += 1;
        } else {
            unique_docs += 1;
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "stats": stats,
            "unique_shards": unique_docs,
            "near_duplicate_shards": duplicates,
        }))?
    );
    Ok(())
}

pub fn execute_corpus_summary() -> Result<()> {
    let base = build_frozen_corpus_manifest();
    let ext1 = extended_permission_cleared_fixtures();
    let ext2 = extended_multilingual_and_code_fixtures();
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "frozen_manifest_docs": base.total_documents,
            "extended_prose_tech_docs": ext1.len(),
            "extended_multilingual_code_docs": ext2.len(),
            "documents_sha256": base.documents_sha256,
        }))?
    );
    Ok(())
}
