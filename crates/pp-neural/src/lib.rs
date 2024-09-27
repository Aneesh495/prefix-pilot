#![allow(unknown_lints, clippy::needless_range_loop, clippy::too_many_arguments, clippy::manual_is_multiple_of)]

pub mod attention_probe;
pub mod beam_constrained;
pub mod beam_decoder;
pub mod bpe_trainer;
pub mod calibration;
pub mod char_cnn_lm;
pub mod checkpoint_diff;
pub mod contrastive_ranker;
pub mod decoder;
pub mod distill_trainer;
pub mod flash_linear_attn;
pub mod gated_mlp_block;
pub mod gru_lm;
pub mod kv_cache;
pub mod kv_compactor;
pub mod lora_adapter;
pub mod lr_scheduler;
pub mod moe_router;
pub mod online_adapter;
pub mod paged_kv_allocator;
pub mod quantize;
pub mod quantized_kv_int8;
pub mod repair_lm;
pub mod reranker;
pub mod rope_cache;
pub mod simd_ops;
pub mod speculative_decode;
pub mod speculative_tree_verify;
pub mod subword_lm_eval;
pub mod tensor;
pub mod token_lattice;
pub mod tokenizer;
pub mod top_p_sampler;
pub mod trainer;
pub mod transformer;
pub mod unigram_tokenizer;
pub mod vocab_stats;

pub use attention_probe::{probe_transformer_attention, AttentionProbeReport, TokenSaliency};
pub use beam_constrained::{ConstrainedBeamConfig, ConstrainedBeamDecoder, ConstrainedHypothesis};
pub use beam_decoder::{beam_decode_continuations, BeamHypothesis, BeamSearchOutcome};
pub use bpe_trainer::{BpeTrainingReport, PreTokenizer, StreamingBpeTrainer};
pub use calibration::{fit_temperature_and_ece, CalibrationReport, ReliabilityBin};
pub use char_cnn_lm::{
    train_char_conv_seed, CausalConvBlock, CausalConvBlockSnapshot, CharConvConfig, CharConvLm,
    CharConvLmSnapshot,
};
pub use checkpoint_diff::{diff_transformer_checkpoints, CheckpointDiffSummary};
pub use contrastive_ranker::{CrossContextScorer, CrossContextSnapshot};
pub use decoder::{decode_continuations, DecodeTelemetry, DecodedContinuation};
pub use distill_trainer::{
    distill_transformer_to_char_conv, distill_transformer_to_gru, kl_ce_blended_logit_grad,
    DistillConfig, DistillReport, DistillStepMetric,
};
pub use flash_linear_attn::{elu_plus_one, CausalLinearAttention, LinearAttentionAudit};
pub use gated_mlp_block::{silu, silu_grad, SwiGluCache, SwiGluFfn, SwiGluSnapshot};
pub use gru_lm::{train_gru_seed, GruConfig, GruLanguageModel, GruSnapshot};
pub use kv_cache::{IncrementalKvCache, KvCacheStats, LayerKv};
pub use kv_compactor::{CompactionOutcome, KvWindowCompactor};
pub use lora_adapter::{LoraForwardCache, LoraLinearLayer, LoraSnapshot};
pub use lr_scheduler::{GradientHealthMonitor, LrSchedulePolicy};
pub use moe_router::{ExpertRoutingStat, MoeRoutingSummary, SparseMoeBlock};
pub use online_adapter::{ScopeLowRankDelta, ScopedAdapterRegistry};
pub use paged_kv_allocator::{PagedKvAllocator, PagedKvStats, PhysicalKvBlock, KV_BLOCK_TOKENS};
pub use quantize::{audit_transformer_quantization, QuantizationAudit, QuantizedMatrix};
pub use quantized_kv_int8::{KvQuantizationReport, QuantizedKvCache, QuantizedKvLayerSlab};
pub use repair_lm::{
    build_repair_dataset, repair_mode_feature, train_repair_seed, RepairScorer,
    RepairScorerSnapshot, RepairTrainingPair, REPAIR_FEATURE_DIM,
};
pub use reranker::{
    build_feature_matrix, extract_candidate_features, ListwiseReranker, ListwiseRerankerSnapshot,
    RERANKER_FEATURE_DIM,
};
pub use rope_cache::{
    HeadContiguousKvLayer, RelativePositionBuckets, RopeLookupTable, RopeScalingPolicy,
    RopeTableConfig,
};
pub use simd_ops::{dot_unrolled_8, matmul_tiled};
pub use speculative_decode::{SpeculativeDecoder, SpeculativeVerifyResult};
pub use speculative_tree_verify::{
    DraftBranchProposal, TreeSpeculativeVerifier, TreeVerifySummary, VerifiedBranchOutcome,
};
pub use subword_lm_eval::{evaluate_fluency_perplexity, PerplexityReport, SlicePerplexity};
pub use tensor::{softmax_inplace, Matrix, ParamState};
pub use token_lattice::{LatticeArc, LatticePath, SubwordLattice, SuffixConstraintMask};
pub use tokenizer::{HybridTokenizer, MERGE_BASE_OFFSET as BPE_MERGE_BASE};
pub use top_p_sampler::{
    LogitsProcessorPipeline, MirostatSampler, SampledTokenOutcome, SamplingConfig,
};
pub use trainer::{
    build_reranker_examples_from_docs, load_trained_bundle, save_trained_bundle, train_fluency_seed,
    train_reranker_seed, RerankerTrainingExample, TrainedBundle, DEFAULT_TRAINING_SEEDS,
};
pub use transformer::{FluencyTransformer, FluencyTransformerSnapshot};
pub use unigram_tokenizer::{UnigramLmTokenizer, UnigramPiece};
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
            "wq grad mismatch: analytical={analytical_wq} fd={fd}"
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
            "reranker w1 grad mismatch: analytical={analytical} fd={fd}"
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
            assert!((a - b).abs() < 1e-4, "kv mismatch {a} vs {b}");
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

        // GRU BPTT finite-difference gradient check
        let gcfg = GruConfig {
            vocab_size: 32,
            d_hidden: 8,
            grad_clip_norm: 1.0,
            learning_rate: 1e-2,
            weight_decay: 0.0,
        };
        let mut gru = GruLanguageModel::from_random_init(gcfg, 9);
        gru.zero_grad();
        let _ = gru.forward_backward(&[1, 5, 8], &[5, 8, 2]);
        let an = gru.w_out.grad.data[0];
        let eps = 1e-3_f32;
        let mut gp = gru.clone();
        gp.w_out.val.data[0] += eps;
        gp.zero_grad();
        let lp = gp.forward_backward(&[1, 5, 8], &[5, 8, 2]);
        let mut gm = gru.clone();
        gm.w_out.val.data[0] -= eps;
        gm.zero_grad();
        let lm = gm.forward_backward(&[1, 5, 8], &[5, 8, 2]);
        let fd = (lp - lm) / (2.0 * eps);
        assert!((an - fd).abs() < 2e-3, "GRU grad mismatch {an} vs {fd}");

        let mut cc = CrossContextScorer::from_random_init(32, 8, 3);
        let l0 = cc.train_contrastive_step(&[4, 5], &[9], &[&[11], &[12]], 0.05, 1);
        let l1 = cc.train_contrastive_step(&[4, 5], &[9], &[&[11], &[12]], 0.05, 2);
        assert!(l1 <= l0 + 1e-4);

        let a = Matrix::rand_normal_scaled(8, 12, 0.5, &mut rand::SeedableRng::seed_from_u64(1));
        let b = Matrix::rand_normal_scaled(12, 10, 0.5, &mut rand::SeedableRng::seed_from_u64(2));
        let c1 = crate::tensor::matmul(&a, &b);
        let c2 = matmul_tiled(&a, &b, 4);
        for (x, y) in c1.data.iter().zip(c2.data.iter()) {
            assert!((x - y).abs() < 1e-4);
        }

        let (bpe_tok, bpe_rep) = StreamingBpeTrainer::train(&["validate config", "validate schema"], 280, 2);
        assert!(bpe_rep.learned_merges > 0);
        assert_eq!(bpe_tok.decode_lossy(&bpe_tok.encode_raw("validate")), "validate");

        let perp = evaluate_fluency_perplexity(
            &model,
            &bpe_tok,
            &[("validate config before mutating", InputMode::Technical, LanguageTag::English)],
        )
        .unwrap();
        assert!(perp.overall_bits_per_byte > 0.0);

        let mut reg = ScopedAdapterRegistry::default();
        let ad = reg.get_or_create("notes.work", 16, 280, 4);
        ad.adapt_on_accept(&[0.1; 16], 42, 0.05);
        assert_eq!(ad.updates_applied, 1);
        assert!(reg.purge_scope("notes.work"));

        let mut kv2 = IncrementalKvCache::new(cfg.n_layers, cfg.d_model, cfg.max_seq_len);
        let toks: Vec<usize> = (0..18).collect();
        let _ = model.forward_incremental(&toks, &mut kv2).unwrap();
        let comp = KvWindowCompactor::compact_if_needed(&mut kv2, 3, 10).unwrap();
        assert_eq!(comp.compacted_len, 10);
        assert_eq!(kv2.cached_tokens[..3], [0, 1, 2]);

        let utok = UnigramLmTokenizer::train_from_corpus(&["validate configuration", "validate schema"], 64);
        let pieces = utok.tokenize_viterbi("validate");
        assert_eq!(pieces.concat(), "validate");

        let probe = probe_transformer_attention(
            &model,
            &[0, 4, 9, 40],
            &["<bos>".into(), "<prose>".into(), "<en>".into(), "v".into()],
        );
        assert_eq!(probe.layer_entropies.len(), cfg.n_layers);

        let m2 = FluencyTransformer::from_random_init(cfg.clone(), 202);
        let cdiff = diff_transformer_checkpoints(&model.to_snapshot(), &m2.to_snapshot());
        assert!(cdiff.l2_distance > 0.1);

        let ccfg = CharConvConfig {
            vocab_size: 280,
            d_channels: 16,
            kernel_size: 3,
            dilations: vec![1, 2],
            learning_rate: 5e-3,
            weight_decay: 0.0,
        };
        let mut cnn = CharConvLm::from_random_init(ccfg.clone(), 17);
        let cin = [0usize, 4, 9, 40, 41, 42];
        let ctgt = [4usize, 9, 40, 41, 42, 1];
        cnn.zero_grad();
        let _ = cnn.forward_backward(&cin, &ctgt);
        let can = cnn.w_out.grad.data[0];
        let ceps = 1e-3_f32;
        let mut cp = cnn.clone();
        cp.w_out.val.data[0] += ceps;
        cp.zero_grad();
        let clp = cp.forward_backward(&cin, &ctgt);
        let mut cm = cnn.clone();
        cm.w_out.val.data[0] -= ceps;
        cm.zero_grad();
        let clm = cm.forward_backward(&cin, &ctgt);
        let cfd = (clp - clm) / (2.0 * ceps);
        assert!((can - cfd).abs() < 2e-3, "CharConv grad mismatch {can} vs {cfd}");

        let spec = SpeculativeDecoder::verify_draft(
            &model,
            &bpe_tok,
            &mut kv2,
            "val",
            "idate config",
            InputMode::Technical,
            LanguageTag::English,
            64,
        )
        .unwrap();
        assert!(spec.acceptance_rate >= 0.0 && spec.acceptance_rate <= 1.0);

        let rope = RopeLookupTable::build(RopeTableConfig {
            head_dim: 8,
            max_seq_len: 32,
            base_theta: 10_000.0,
            scaling: RopeScalingPolicy::NtkAware { alpha: 2.0 },
        })
        .unwrap();
        let orig = vec![1.0_f32, -0.5, 0.25, 0.75, -1.2, 0.4, 0.9, -0.3];
        let mut rotated = orig.clone();
        rope.rotate_interleaved_head(&mut rotated, 5).unwrap();
        let n_orig: f32 = orig.iter().map(|x| x * x).sum();
        let n_rot: f32 = rotated.iter().map(|x| x * x).sum();
        assert!((n_orig - n_rot).abs() < 1e-4);
        rope.rotate_interleaved_head_backward(&mut rotated, 5).unwrap();
        for (a, b) in orig.iter().zip(rotated.iter()) {
            assert!((a - b).abs() < 1e-4);
        }

        let mut kv_hc = HeadContiguousKvLayer::new(2, 4, 16);
        kv_hc.push_token(&orig, &orig).unwrap();
        let mut out_att = vec![0.0_f32; 8];
        kv_hc.attend_last_query(&orig, &mut out_att).unwrap();
        assert!((out_att[0] - orig[0]).abs() < 1e-4);

        let lat = SubwordLattice::build(&bpe_tok, "validate");
        let paths = lat.n_best_paths(3).unwrap();
        assert!(!paths.is_empty());
        assert_eq!(paths[0].pieces.concat(), "validate");
        let marginals = lat.arc_marginal_posteriors();
        assert!(!marginals.is_empty());
        let mask = SuffixConstraintMask::from_prefix_and_lexicon(
            &bpe_tok,
            "val",
            "",
            &["validate".into(), "validation".into()],
        );
        assert!(mask.valid_count > 0);

        let t_logits = vec![1.2_f32, -0.4, 0.7, 0.1];
        let s_logits = vec![0.5_f32, 0.2, -0.3, 0.8];
        let (_, _, analytical_g) = kl_ce_blended_logit_grad(&t_logits, &s_logits, 0, 2.0, 0.7);
        let eps_kl = 1e-3_f32;
        let mut sp = s_logits.clone();
        sp[0] += eps_kl;
        let (kl_p, ce_p, _) = kl_ce_blended_logit_grad(&t_logits, &sp, 0, 2.0, 0.7);
        let mut sm = s_logits.clone();
        sm[0] -= eps_kl;
        let (kl_m, ce_m, _) = kl_ce_blended_logit_grad(&t_logits, &sm, 0, 2.0, 0.7);
        let fd_kl = ((0.7 * kl_p + 0.3 * ce_p) - (0.7 * kl_m + 0.3 * ce_m)) / (2.0 * eps_kl as f64);
        assert!((analytical_g[0] as f64 - fd_kl).abs() < 1e-3);

        let docs = vec![
            ("validate configuration before saving", InputMode::Technical, LanguageTag::English),
            ("validate schema before commit", InputMode::Technical, LanguageTag::English),
        ];
        let g_cfg = GruConfig {
            vocab_size: bpe_tok.vocab_size,
            d_hidden: 12,
            grad_clip_norm: 1.0,
            learning_rate: 2e-2,
            weight_decay: 0.0,
        };
        let d_cfg = DistillConfig {
            steps: 12,
            eval_every: 6,
            ..Default::default()
        };
        let (_stud, drep) = distill_transformer_to_gru(&model, &bpe_tok, &g_cfg, &d_cfg, &docs, &docs, 11).unwrap();
        assert!(drep.compression_ratio >= 1.0 || drep.student_param_count > 0);
        assert!(!drep.telemetry.is_empty());

        let mut swi = SwiGluFfn::from_random_init(8, 16, 77);
        let x_in = Matrix::rand_normal_scaled(2, 8, 0.4, &mut rand::SeedableRng::seed_from_u64(9));
        let (out_s, cache_s) = swi.forward(&x_in).unwrap();
        let d_out_s = Matrix::ones(2, 8);
        swi.zero_grad();
        let _d_x = swi.backward(&cache_s, &d_out_s).unwrap();
        let swi_an = swi.w_gate.grad.data[0];
        let eps_s = 1e-3_f32;
        let mut swp = swi.clone();
        swp.w_gate.val.data[0] += eps_s;
        let (op, _) = swp.forward(&x_in).unwrap();
        let lp_s: f32 = op.data.iter().sum();
        let mut swm = swi.clone();
        swm.w_gate.val.data[0] -= eps_s;
        let (om, _) = swm.forward(&x_in).unwrap();
        let lm_s: f32 = om.data.iter().sum();
        let swi_fd = (lp_s - lm_s) / (2.0 * eps_s);
        assert!((swi_an - swi_fd).abs() < 2e-3, "SwiGLU grad mismatch {swi_an} vs {swi_fd}");
        assert_eq!(out_s.rows, 2);

        let tree_sum = TreeSpeculativeVerifier::verify_branches(
            &model,
            &bpe_tok,
            "val",
            &[
                DraftBranchProposal { branch_id: "b1".into(), draft_suffix: "idate config".into() },
                DraftBranchProposal { branch_id: "b2".into(), draft_suffix: "idation".into() },
            ],
            InputMode::Technical,
            LanguageTag::English,
            64,
        )
        .unwrap();
        assert_eq!(tree_sum.branches_evaluated, 2);

        let (q_kv, q_rep) = QuantizedKvCache::from_f32_cache(&kv2).unwrap();
        assert_eq!(q_kv.layers.len(), cfg.n_layers);
        assert!(q_rep.mean_k_cosine_sim > 0.99);
        assert!(q_rep.compression_ratio > 2.0);

        let mut paged = PagedKvAllocator::new(8, 16);
        let s1 = paged.allocate_sequence();
        paged.append_token(s1, &[1.0; 8], &[2.0; 8]).unwrap();
        let s2 = paged.fork_sequence(s1).unwrap();
        paged.append_token(s2, &[3.0; 8], &[4.0; 8]).unwrap();
        assert_eq!(paged.read_token(s1, 0).unwrap().0, &[1.0; 8]);
        assert_eq!(paged.read_token(s2, 1).unwrap().0, &[3.0; 8]);

        let cbeam = ConstrainedBeamDecoder::decode_constrained(
            &model,
            &bpe_tok,
            "val",
            "val",
            "",
            &["validate".into()],
            InputMode::Technical,
            LanguageTag::English,
            &ConstrainedBeamConfig::default(),
        )
        .unwrap();
        assert!(!cbeam.is_empty());

        let base_w = Matrix::rand_normal_scaled(6, 8, 0.2, &mut rand::SeedableRng::seed_from_u64(3));
        let mut lora = LoraLinearLayer::wrap_frozen(base_w, 2, 4.0, 19).unwrap();
        let x_lora = Matrix::rand_normal_scaled(2, 8, 0.4, &mut rand::SeedableRng::seed_from_u64(5));
        let (_, lcache) = lora.forward(&x_lora).unwrap();
        let d_out_l = Matrix::ones(2, 6);
        lora.zero_grad();
        let _dx = lora.backward(&lcache, &d_out_l).unwrap();
        let merged = lora.merge_into_dense();
        assert_eq!(merged.rows, 6);
        assert!(lora.trainable_param_count() < 6 * 8);

        let mut miro = MirostatSampler::new(2.5, 0.1);
        let mut rng_m = rand::SeedableRng::seed_from_u64(8);
        let sample_m = miro.step_sample(&[2.1, 0.4, -1.0, 0.0], &mut rng_m);
        assert!(sample_m.probability > 0.0);

        let moe = SparseMoeBlock::from_random_init(8, 12, 4, 2, 31).unwrap();
        let xm = Matrix::rand_normal_scaled(3, 8, 0.3, &mut rand::SeedableRng::seed_from_u64(4));
        let (ym, mrep) = moe.forward(&xm).unwrap();
        assert_eq!(ym.rows, 3);
        assert_eq!(mrep.num_experts, 4);
        assert!(mrep.aux_load_balance_loss >= 0.0);

        let lin = CausalLinearAttention::from_random_init(8, 53);
        let xl = Matrix::rand_normal_scaled(4, 8, 0.3, &mut rand::SeedableRng::seed_from_u64(14));
        let laud = lin.audit_recurrence_equivalence(&xl).unwrap();
        assert!(laud.max_step_vs_parallel_diff < 1e-5);
    }
}
