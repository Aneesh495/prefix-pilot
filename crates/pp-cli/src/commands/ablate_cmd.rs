use pp_evidence::{
    build_frozen_corpus_manifest, load_corpus_manifest, run_architecture_ablation,
    save_corpus_manifest,
};
use pp_neural::{
    audit_tokenizer, audit_transformer_quantization, FluencyTransformer, HybridTokenizer,
    StreamingBpeTrainer, UnigramLmTokenizer,
};
use pp_types::{EngineConfig, InputMode, LanguageTag, Result};
use std::fs;
use std::path::Path;

pub fn execute_ablate(data_dir: &Path, out_path: Option<&Path>, steps: usize) -> Result<()> {
    let cfg = EngineConfig::default();
    let manifest = if data_dir.join("corpus_manifest.json").exists() {
        load_corpus_manifest(data_dir)?
    } else {
        let m = build_frozen_corpus_manifest();
        save_corpus_manifest(&m, data_dir)?;
        m
    };

    let rep = run_architecture_ablation(&cfg, &manifest, steps)?;
    let json = serde_json::to_string_pretty(&rep)?;
    if let Some(p) = out_path {
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(p, &json)?;
    }
    println!("{}", json);
    Ok(())
}

pub fn execute_tokenizer_compare(data_dir: &Path) -> Result<()> {
    let manifest = if data_dir.join("corpus_manifest.json").exists() {
        load_corpus_manifest(data_dir)?
    } else {
        build_frozen_corpus_manifest()
    };
    let train_strs: Vec<&str> = manifest
        .documents
        .iter()
        .filter(|d| d.split == "train")
        .map(|d| d.text.as_str())
        .collect();
    let test_docs: Vec<(&str, InputMode, LanguageTag)> = manifest
        .documents
        .iter()
        .filter(|d| d.split == "test")
        .map(|d| (d.text.as_str(), d.mode, d.language))
        .collect();

    let byte_only = HybridTokenizer::new_byte_only(272);
    let (bpe_tok, bpe_rep) = StreamingBpeTrainer::train(&train_strs, 384, 2);
    let unigram = UnigramLmTokenizer::train_from_corpus(&train_strs, 128);

    let byte_audit = audit_tokenizer(&byte_only, &test_docs);
    let bpe_audit = audit_tokenizer(&bpe_tok, &test_docs);
    let uni_tokens: usize = test_docs
        .iter()
        .map(|(t, _, _)| unigram.tokenize_viterbi(t).len())
        .sum();

    let model = FluencyTransformer::from_random_init(EngineConfig::default().neural, 101);
    let q_audit = audit_transformer_quantization(&model);

    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "byte_only_tokens": byte_audit.slice_stats.iter().map(|s| s.total_tokens).sum::<usize>(),
            "bpe_tokens": bpe_audit.slice_stats.iter().map(|s| s.total_tokens).sum::<usize>(),
            "bpe_training_report": bpe_rep,
            "unigram_viterbi_tokens": uni_tokens,
            "bpe_lossless": bpe_audit.roundtrip_lossless_verified,
            "transformer_int8_audit": q_audit,
        }))?
    );
    Ok(())
}
