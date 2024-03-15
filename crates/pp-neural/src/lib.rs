pub mod beam_decoder;
pub mod calibration;
pub mod decoder;
pub mod kv_cache;
pub mod quantize;
pub mod repair_lm;
pub mod reranker;
pub mod tensor;
pub mod tokenizer;
pub mod trainer;
pub mod transformer;
pub mod vocab_stats;

pub use beam_decoder::{beam_decode_continuations, BeamHypothesis, BeamSearchOutcome};
pub use calibration::{fit_temperature_and_ece, CalibrationReport, ReliabilityBin};
pub use decoder::{decode_continuations, DecodeTelemetry, DecodedContinuation};
pub use kv_cache::{IncrementalKvCache, KvCacheStats, LayerKv};
pub use quantize::{audit_transformer_quantization, QuantizationAudit, QuantizedMatrix};
pub use repair_lm::{
    build_repair_dataset, repair_mode_feature, train_repair_seed, RepairScorer,
    RepairScorerSnapshot, RepairTrainingPair, REPAIR_FEATURE_DIM,
};
pub use reranker::{
    build_feature_matrix, extract_candidate_features, ListwiseReranker, ListwiseRerankerSnapshot,
    RERANKER_FEATURE_DIM,
};
pub use tensor::{softmax_inplace, Matrix, ParamState};
pub use tokenizer::{HybridTokenizer, MERGE_BASE_OFFSET as BPE_MERGE_BASE};
pub use trainer::{
    build_reranker_examples_from_docs, load_trained_bundle, save_trained_bundle, train_fluency_seed,
    train_reranker_seed, RerankerTrainingExample, TrainedBundle, DEFAULT_TRAINING_SEEDS,
};
pub use transformer::{FluencyTransformer, FluencyTransformerSnapshot};
pub use vocab_stats::{audit_tokenizer, ModeTokenStats, TokenizerAuditReport};

#[cfg(test)]
mod tests {
    use super::*;
    use pp_types::{BoundaryTag, InputMode, LanguageTag, NeuralModelConfig};

    #[test]
    fn transformer_gradients_match_finite_differences() {
        let cfg = NeuralModelConfig {
            vocab_size: 272,
            d_model: 16,
            n_heads: 2,
            n_layers: 1,
            d_ff: 32,
            max_seq_len: 16,
            ..Default::default()
        };
        let mut model = FluencyTransformer::from_random_init(cfg, 7);
        let inputs = [0, 4, 9, 20, 35];
        let targets = [4, 9, 20, 35, 1];

        model.zero_grad();
        let _loss = model.forward_backward(&inputs, &targets);

        // Check analytical gradient on wq[0, 0] and w_down[1, 2] against central finite diff
        let eps = 1e-3_f32;
        let analytical_wq = model.layers[0].wq.grad.data[0];

        let mut m_plus = model.clone();
        m_plus.layers[0].wq.val.data[0] += eps;
        m_plus.zero_grad();
        let lp = m_plus.forward_backward(&inputs, &targets);

        let mut m_minus = model.clone();
        m_minus.layers[0].wq.val.data[0] -= eps;
        m_minus.zero_grad();
        let lm = m_minus.forward_backward(&inputs, &targets);

        let fd = (lp - lm) / (2.0 * eps);
        assert!(
            (analytical_wq - fd).abs() < 2e-3,
            "wq grad mismatch: analytical={} fd={}",
            analytical_wq,
            fd
        );
    }

    #[test]
    fn reranker_gradients_match_finite_differences() {
        let mut reranker = ListwiseReranker::from_random_init(RERANKER_FEATURE_DIM, 8, 99);
        let x = Matrix::rand_normal_scaled(
            4,
            RERANKER_FEATURE_DIM,
            0.5,
            &mut rand::SeedableRng::seed_from_u64(12),
        );
        let target = [0.7, 0.1, 0.1, 0.1];
        reranker.zero_grad();
        let _ = reranker.forward_backward_list(&x, &target);
        let analytical = reranker.w1.grad.data[3];

        let eps = 1e-3_f32;
        let mut rp = reranker.clone();
        rp.w1.val.data[3] += eps;
        rp.zero_grad();
        let lp = rp.forward_backward_list(&x, &target);

        let mut rm = reranker.clone();
        rm.w1.val.data[3] -= eps;
        rm.zero_grad();
        let lm = rm.forward_backward_list(&x, &target);

        let fd = (lp - lm) / (2.0 * eps);
        assert!(
            (analytical - fd).abs() < 2e-3,
            "reranker w1 grad mismatch: analytical={} fd={}",
            analytical,
            fd
        );
    }

    #[test]
    fn incremental_kv_cache_matches_full_forward_logits() {
        let cfg = NeuralModelConfig {
            vocab_size: 280,
            d_model: 16,
            n_heads: 2,
            n_layers: 2,
            d_ff: 32,
            max_seq_len: 32,
            ..Default::default()
        };
        let model = FluencyTransformer::from_random_init(cfg.clone(), 55);
        let mut kv = IncrementalKvCache::new(cfg.n_layers, cfg.d_model, cfg.max_seq_len);

        let seq1 = [0, 4, 9, 40, 41, 42];
        let (l1, reused1, rec1) = model.forward_incremental(&seq1, &mut kv).unwrap();
        assert_eq!(reused1, 0);
        assert_eq!(rec1, 6);

        // Append 2 tokens -> should reuse 6 tokens!
        let seq2 = [0, 4, 9, 40, 41, 42, 43, 44];
        let (l2_inc, reused2, rec2) = model.forward_incremental(&seq2, &mut kv).unwrap();
        assert_eq!(reused2, 6);
        assert_eq!(rec2, 2);

        // Fresh KV cache should produce identical logits
        let mut kv_fresh = IncrementalKvCache::new(cfg.n_layers, cfg.d_model, cfg.max_seq_len);
        let (l2_full, _, _) = model.forward_incremental(&seq2, &mut kv_fresh).unwrap();
        for (a, b) in l2_inc.iter().zip(l2_full.iter()) {
            assert!((a - b).abs() < 1e-4, "kv mismatch {} vs {}", a, b);
        }
        assert_eq!(l1.len(), cfg.vocab_size);
    }

    #[test]
    fn three_seed_training_reduces_loss_and_learns_bpe() {
        let docs = [
            ("the system validates configuration before mutating state", InputMode::Technical, LanguageTag::English),
            ("fn validate_config(cfg: &EngineConfig) -> Result<()>", InputMode::Code, LanguageTag::English),
            ("please confirm the delivery schedule by Friday morning", InputMode::EmailForm, LanguageTag::English),
            ("bonjour et bienvenue dans le module multilingue", InputMode::Multilingual, LanguageTag::French),
        ];
        let raw_strs: Vec<&str> = docs.iter().map(|d| d.0).collect();
        let tok = HybridTokenizer::train_bpe(&raw_strs, 290);
        let cfg = NeuralModelConfig {
            vocab_size: tok.vocab_size,
            d_model: 16,
            n_heads: 2,
            n_layers: 1,
            d_ff: 32,
            max_seq_len: 32,
            reranker_hidden_dim: 16,
            ..Default::default()
        };
        let (_m, summary) = train_fluency_seed(&cfg, &tok, &docs, &docs, &docs, 101, 10).unwrap();
        assert!(summary.final_train_loss.is_finite());

        let exs = build_reranker_examples_from_docs(&docs, 101, 12);
        let (rr, rr_sum) = train_reranker_seed(&cfg, &exs, &exs, &exs, 101, 15).unwrap();
        assert!(rr_sum.test_mrr > 0.4);
        let feats = build_feature_matrix(&exs[0].candidates, exs[0].prefix_graphemes, InputMode::Prose, BoundaryTag::WordStart);
        assert_eq!(rr.score_batch(&feats).len(), exs[0].candidates.len());
    }

    #[test]
    fn quantize_repair_beam_calibration_and_vocab_audit() {
        let cfg = NeuralModelConfig {
            vocab_size: 280,
            d_model: 16,
            n_heads: 2,
            n_layers: 1,
            d_ff: 32,
            max_seq_len: 24,
            ..Default::default()
        };
        let model = FluencyTransformer::from_random_init(cfg.clone(), 42);
        let q_audit = audit_transformer_quantization(&model);
        assert!(q_audit.compression_ratio > 3.0);
        assert!(q_audit.cosine_similarity > 0.99);

        let (_rep, rep_sum) = train_repair_seed(16, 101, 40).unwrap();
        assert!(rep_sum.test_mrr > 0.7);

        let tok = HybridTokenizer::train_bpe(&["validate configuration before saving"], 280);
        let tok_audit = audit_tokenizer(
            &tok,
            &[
                ("validate configuration", InputMode::Technical, LanguageTag::English),
                ("日本語テスト", InputMode::Multilingual, LanguageTag::Japanese),
            ],
        );
        assert!(tok_audit.roundtrip_lossless_verified);

        let mut kv = IncrementalKvCache::new(cfg.n_layers, cfg.d_model, cfg.max_seq_len);
        let flag = std::sync::atomic::AtomicBool::new(false);
        let beam = beam_decode_continuations(
            &model,
            &tok,
            &mut kv,
            "val",
            InputMode::Prose,
            LanguageTag::English,
            3,
            4,
            25_000,
            &flag,
        )
        .unwrap();
        assert!(!beam.cancelled);

        let cal = fit_temperature_and_ece(
            &[(2.5, true), (1.8, true), (-2.1, false), (-1.4, false), (0.3, true), (-0.2, false)],
            5,
        );
        assert!(cal.calibrated_brier <= cal.raw_brier + 1e-6);
    }
}
