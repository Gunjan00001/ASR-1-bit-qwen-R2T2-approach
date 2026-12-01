# Graph Report - src  (2026-11-30)

## Corpus Check
- Corpus is ~37,789 words - fits in a single context window. You may not need a graph.

## Summary
- 894 nodes · 1913 edges · 51 communities (33 shown, 18 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 96 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Ternary codec & packing
- LibriSpeech data loading
- Eval data & integrity
- Layer sensitivity analysis
- Model loading & aligned cache
- Qwen engine adapters
- Streaming prefix & LSP
- Activation observers
- QAT optimizer & training
- BitLinear quantization core
- Streaming token codec & rollback
- Forced aligner
- BitLinear layer ops
- Ternary/int4 packing
- Stage-0 eval harness
- WER/CER metrics
- QEC hooks
- Packed model loader
- Precision allocation
- Portable streaming decoder
- Streaming SFT examples
- Candidate comparison
- QAT diagnostics
- Build scripts & figures
- Quantization profiling
- Plot theme
- PTQ linear
- Rollout examples & filters
- Compression figures
- Streaming recipe history
- PTQ inference
- Run filtering
- GGUF/binary export
- Quantized weight records
- Experiment model
- Figure helpers
- Training stability figures
- Distillation loss
- Experiment comparison figures
- HF tokenizer codec
- Model prep patches
- Activation calibration
- Precision co-training
- State-dict size

## God Nodes (most connected - your core abstractions)
1. `BitLinear` - 36 edges
2. `write_packed_checkpoint()` - 22 edges
3. `PackedCheckpoint` - 19 edges
4. `stream_transcribe_portable()` - 19 edges
5. `Dataset` - 19 edges
6. `apply_packed_to_model()` - 16 edges
7. `iter_librispeech()` - 15 edges
8. `PackedFormatError` - 15 edges
9. `_require()` - 15 edges
10. `_load_eval_from_row()` - 15 edges

## Surprising Connections (you probably didn't know these)
- `SensitivityAnalyzer` --uses--> `BitLinear`  [INFERRED]
  asr1bit/analysis/sensitivity.py → asr1bit/bitlinear.py
- `write_packed_checkpoint()` --uses--> `BitLinear`  [INFERRED]
  asr1bit/packed/checkpoint.py → asr1bit/bitlinear.py
- `apply_packed_to_model()` --uses--> `BitLinear`  [INFERRED]
  asr1bit/packed/loader.py → asr1bit/bitlinear.py
- `assert_parameter_parity()` --uses--> `BitLinear`  [INFERRED]
  asr1bit/packed/loader.py → asr1bit/bitlinear.py
- `apply_layer_policy()` --uses--> `BitLinear`  [INFERRED]
  asr1bit/replace.py → asr1bit/bitlinear.py

## Import Cycles
- None detected.

## Communities (51 total, 18 thin omitted)

### Community 0 - "Ternary codec & packing"
Cohesion: 0.07
Nodes (25): _as_flat_codes(), base3_bytes(), codes_from_sequence(), pack_ternary_codes(), pack_ternary_digits(), padding_trits(), slot2_bytes(), unpack_ternary_codes() (+17 more)

### Community 1 - "LibriSpeech data loading"
Cohesion: 0.06
Nodes (23): _hf_audio(), iter_librispeech(), iter_utterances(), _librispeech_parquet_pattern(), load_audio(), load_manifest(), load_utterance_cache(), _select_rows() (+15 more)

### Community 2 - "Eval data & integrity"
Cohesion: 0.10
Nodes (34): _assert_close(), BaselineReference, best_single_split_historical(), _current_key(), DataIntegrityError, _effective_bits(), EvalResult, _float() (+26 more)

### Community 3 - "Layer sensitivity analysis"
Cohesion: 0.07
Nodes (16): aggregate_by_component(), LayerSensitivity, SensitivityAnalyzer, hook(), apply_layer_policy(), apply_mixed_precision(), predicate(), component_of() (+8 more)

### Community 4 - "Model loading & aligned cache"
Cohesion: 0.07
Nodes (8): load_ternary_model(), utts_key(), WordsCache, load_checkpoint(), save_checkpoint(), shadow_state(), step_checkpoint_path(), build_lr_lambda()

### Community 5 - "Qwen engine adapters"
Cohesion: 0.10
Nodes (13): QwenEngine, build_transformers_batch_decode_fn(), decode_batch(), build_transformers_batch_generate_fn(), generate_batch(), build_transformers_decode_fn(), decode_fn(), environment_report() (+5 more)

### Community 6 - "Streaming prefix & LSP"
Cohesion: 0.08
Nodes (11): _snap_text(), chunk_size_samples(), common_prefix_len(), emit_stable(), flush_lsp(), LSPState, truncate_diverse_loop(), truncate_trailing_loop() (+3 more)

### Community 7 - "Activation observers"
Cohesion: 0.14
Nodes (15): ActivationObserver, collect_activation_stats(), apply_guard(), build_guarded_decode_fn(), decode_fn(), ChunkInfo, _decode_ids(), _event() (+7 more)

### Community 8 - "QAT optimizer & training"
Cohesion: 0.09
Nodes (14): build_optimizer(), check_finite_grads(), freeze_non_bitlinear(), grad_norms(), int4_code_stats(), progressive_alpha(), quantization_delay_alpha(), reinitialize_int4_scales() (+6 more)

### Community 9 - "BitLinear quantization core"
Cohesion: 0.16
Nodes (10): materialize_effective_weights(), canonical_ternary_codes(), canonical_ternary_scale(), _group_view(), quantize_2bit(), quantize_4bit(), quantize_binary(), quantize_int4() (+2 more)

### Community 10 - "Streaming token codec & rollback"
Cohesion: 0.11
Nodes (8): parse_stream_output(), rollback_prefix(), TokenCodec, collect_streaming_samples(), interleave_with_ratio(), prompt_tail(), split_result(), StreamingSample

### Community 11 - "Forced aligner"
Cohesion: 0.12
Nodes (6): align_words(), AlignedWord, alignment_covers(), chunk_examples(), ChunkExample, build_aligned_examples()

### Community 13 - "Ternary/int4 packing"
Cohesion: 0.16
Nodes (10): int4_codes(), pack_int4_4bit(), pack_int4_codes(), pack_ternary_2bit(), pack_ternary_base3(), pack_ternary_base3_bytes(), pack_ternary_codes(), packed_weight_bytes() (+2 more)

### Community 14 - "Stage-0 eval harness"
Cohesion: 0.13
Nodes (9): _append_row(), _load_completed(), max_new_tokens_for_mode(), run_baseline(), chunk_latency_stats(), coverage_fraction(), estimate_wall_seconds(), recommend_subsample() (+1 more)

### Community 15 - "WER/CER metrics"
Cohesion: 0.18
Nodes (9): corpus_cer(), corpus_wer(), _metric(), _prepare(), wer(), evaluate(), evaluate_precisions(), evaluate_streaming() (+1 more)

### Community 16 - "QEC hooks"
Cohesion: 0.12
Nodes (3): hooked_layers(), QECController, relative_output_error()

### Community 17 - "Packed model loader"
Cohesion: 0.18
Nodes (6): apply_packed_to_model(), assert_parameter_parity(), _expected_state_names(), LoadReport, load_packed_model(), dequantize_weights()

### Community 18 - "Precision allocation"
Cohesion: 0.18
Nodes (7): allocation_summary(), AllocationPlan, greedy_allocation(), LayerProfile, _sensitivity(), CalibrationSpec, build_plan()

### Community 19 - "Portable streaming decoder"
Cohesion: 0.21
Nodes (3): stream_transcribe_portable(), ASRStreamingState, ChunkedStreamer

### Community 20 - "Streaming SFT examples"
Cohesion: 0.17
Nodes (6): build_distill_examples(), build_onpolicy_examples(), build_op_keep(), collect_op_examples(), rollout_onpolicy_examples(), select_evenly()

### Community 21 - "Candidate comparison"
Cohesion: 0.20
Nodes (8): best_candidates(), Dataset, delta_vs_baseline(), summarize(), fig_delta_vs_baseline(), fig_split_tradeoff(), fig_research_decision(), style_axes()

### Community 22 - "QAT diagnostics"
Cohesion: 0.22
Nodes (7): is_decoder_projection(), layer_name(), load_qat_weights(), load_safetensors_shards(), load_safetensors_weights(), load_sensitivity(), write_diagnostics()

### Community 23 - "Build scripts & figures"
Cohesion: 0.14
Nodes (4): build_all(), _manifest_figure(), ordered_unique(), save_figure()

### Community 24 - "Quantization profiling"
Cohesion: 0.20
Nodes (6): profile_layers(), _grouped(), pack_codes(), quantize_weight(), relative_error(), unpack_codes()

### Community 25 - "Plot theme"
Cohesion: 0.15
Nodes (6): apply_theme(), figure_note(), fmt_delta(), panel_title(), truncate(), value_label()

### Community 27 - "Rollout examples & filters"
Cohesion: 0.16
Nodes (4): clean_stream_text(), is_degenerate(), gold_coverage(), continuation()

### Community 28 - "Compression figures"
Cohesion: 0.20
Nodes (7): _dot_label(), fig_quantization_compression(), _label_for_historical(), _cluster_labels(), fig_accuracy_vs_size(), fmt_wer(), label_point()

### Community 30 - "PTQ inference"
Cohesion: 0.18
Nodes (5): load_ptq_plan(), load_ptq_state_dict(), ptq_state_dict(), PTQSpec, replace_ptq_layers()

### Community 31 - "Run filtering"
Cohesion: 0.17
Nodes (4): filter_runs(), stage0_runs(), subsample_offline_runs(), WERReport

### Community 32 - "GGUF/binary export"
Cohesion: 0.25
Nodes (3): export_gguf(), pack_binary(), pack_ternary()

### Community 34 - "Experiment model"
Cohesion: 0.32
Nodes (3): Experiment, _label_for_experiment(), _row_color()

### Community 35 - "Figure helpers"
Cohesion: 0.29
Nodes (4): fig_streaming_recipe_history(), fig_layer_sensitivity(), clean_legend(), figure_title()

### Community 36 - "Training stability figures"
Cohesion: 0.39
Nodes (3): _draw_run(), fig_training_stability(), _rolling_median()

## Knowledge Gaps
- **18 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `BitLinear` connect `BitLinear layer ops` to `Ternary codec & packing`, `Layer sensitivity analysis`, `QAT optimizer & training`, `BitLinear quantization core`, `WER/CER metrics`, `QEC hooks`, `Packed model loader`?**
  _High betweenness centrality (0.072) - this node is a cross-community bridge._
- **Are the 16 inferred relationships involving `BitLinear` (e.g. with `SensitivityAnalyzer` and `write_packed_checkpoint()`) actually correct?**
  _`BitLinear` has 16 INFERRED edges - model-reasoned connections that need verification._
- **Should `Ternary codec & packing` be split into smaller, more focused modules?**
  _Cohesion score 0.06559356136820925 - nodes in this community are weakly interconnected._
- **Why does `SensitivityAnalyzer` connect `Layer sensitivity analysis` to `BitLinear layer ops`?**
  _High betweenness centrality (0.026) - this node is a cross-community bridge._
- **Should `LibriSpeech data loading` be split into smaller, more focused modules?**
  _Cohesion score 0.05764145954521417 - nodes in this community are weakly interconnected._
- **Why does `QECController` connect `QEC hooks` to `BitLinear layer ops`?**
  _High betweenness centrality (0.024) - this node is a cross-community bridge._
- **Should `Eval data & integrity` be split into smaller, more focused modules?**
  _Cohesion score 0.09877551020408164 - nodes in this community are weakly interconnected._