# Graph Report - ASR 1bit qwen  (2026-12-01)

## Corpus Check
- 793 files · ~4,687,209 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 185 file(s) not represented in the graph (top: .pbs 139, .csv 35, .pt 5)

## Summary
- 3251 nodes · 6488 edges · 189 communities (156 shown, 33 thin omitted)
- Extraction: 92% EXTRACTED · 8% INFERRED · 0% AMBIGUOUS · INFERRED: 488 edges (avg confidence: 0.91)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `26d05709`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- checkpoint.py
- iter_librispeech
- data.py
- pathlib
- json
- csv
- build_repetition_taxonomy.py
- ActivationObserver
- qat.py
- torch
- test_train_sft.py
- Lab notes (append-only)
- BitLinear
- test_trainer_rollout.py
- baseline
- analyze_base3_loops.py
- QECController
- B-versus-C downstream divergence report
- 2026-10-10 — Session: Stage 1 on the JIIT A100 cluster
- guards.py
- Dataset
- diagnostics.py
- Part 3 — The story, in order (what we did, why, what broke)
- build.py
- quantize_ternary
- wer.py
- Quantization method review: native 4-bit QAT vs calibrated PTQ
- main
- LSPState
- compression.py
- ptq/__init__.py
- align.py
- chunk_examples
- quant_pack.py
- apply_layer_policy
- Next experiments — plan and pre-registration
- PackedCheckpoint
- bitlinear.py
- Experiment
- dataset.py
- write_packed_checkpoint
- apply_packed_to_model
- test_stream.py
- stage0.yaml
- Next experiments — results
- main
- pytest
- GPU Access on This Cluster
- run_baseline
- ChunkedStreamer
- Figures — the current visual system
- WordsCache
- normalize_text
- run_kaggle_gate.sh
- PTQLinear
- apply_mixed_precision
- examples.py
- base.yaml
- Any
- rollback_prefix
- replace.py
- TestCollectStreamingSamples
- capture_run
- diag_generation.py
- test_ptq.py
- text.py
- compare_wer.py
- stage0_runs
- stream_transcribe_portable
- build_onpolicy_examples
- gold_coverage
- Activity log (append-only)
- Base-3 ternary ASR: complete research report
- Base-3 streaming robustness: near-periodic and EOS-aware repetition research
- Bonsai-inspired quantization — final report
- Current figures
- ASR-1-bit-Qwen: 1-Bit Streaming ASR (Qwen-only)
- environment_report
- analyze_layer_sensitivity.py
- main
- check_finite_grads
- Base-3 reproducibility record
- Streaming robustness validation: near-periodic and EOS-aware guards
- manifest.json
- Kaggle setup — Stage 0 baseline & T0.0 spike
- build_distill_examples
- Quantization research decision — 4-bit QAT and calibrated PTQ
- Base-3 accuracy analysis
- Strategy B completion report
- analyze_base3_eval.py
- chunk_latency_stats
- wer
- rollout_onpolicy_examples
- _FakeInputs
- Final research report — accuracy-compression recovery experiments
- Project status — ASR-1-bit-Qwen
- diag_quant_error.py
- distillation_loss
- truncate_trailing_loop
- Same-GPU A/B/C diagnostic report
- Phases
- GPU access guide — JIIT cluster (`jiit-gpu01`)
- QEC experiment — pre-registered plan and results
- Streaming-state distillation — controlled results
- Visualization audit and redesign
- .read_ternary
- install_fast_tokenizer.py
- main
- TokenizerCodec
- .update
- conftest.py
- _FakeOfficialModel
- EOS termination and streaming loop research
- Base-3 B/C layer-2 q_proj isolation report
- Quantization recovery research — reducing ternary damage in streaming ASR
- compare_bc_qproj_same_process.py
- continuation
- Changelog / checkpoints
- Base-3 ablation studies
- Base-3 compression analysis
- Base-3 final validation report
- Base-3 repetition-loop robustness
- Near-periodic repetition detection
- Base-3 Strategy A/B report
- Dream-RSI — one-page reference note
- Handoff — ASR-1-bit-Qwen (for the next agent/developer)
- Quantization pilot results — INT4 and calibrated PTQ
- Research consolidation — ASR-1-bit-Qwen (2026-12-01)
- Stage 1 results — A100 session (2026-10-10)
- Streaming-state distillation — design (implemented, pre-registered)
- test_cotrain.py
- Rules — ASR-1-bit-Qwen (binding for agents and developers)
- _run_case
- cotrain_alpha
- Base-3 inference performance
- 5. Token-level mechanism (320 ms trace)
- Base-3 repetition failure taxonomy
- Code guide — how this repository is organised and how to keep it readable
- Experiment manifest (Phase 0 baseline)
- make_sft_labels
- 8. Results
- Research decision
- Stage 1 results (T1.4/T1.5) — gate NOT met
- audit_int4_scales.py
- diag_projection.py
- export.py
- StreamTrace
- truncate_diverse_loop
- progressive_alpha
- training.py
- Activation-INT8 arm — results
- Bonsai 2 — primary-source research notes
- 9. Staged plan
- Stage 3 — scaling to the 1.7B (results)
- Stage 4 — streaming results (official Qwen3-ASR prefix algorithm)
- compare_streaming_parity.py
- QuantizedWeight
- b17 diagnostic report — FFN-only quantization (attention fp16)
- Experiment audit — authoritative record
- 10. Experiment 2 results (co-training)
- 2. Hypotheses for reducing ternary damage
- build_base3_metrics_summary.py
- subsample_offline_runs
- load_model
- quantization_delay_alpha
- HistoricalArm
- TestStochasticRounding
- Teacher-anchor audit (Phase 6, first task)
- Local CPU normalizer validation (transformers backend, offline)
- parse_stream_output
- _Block
- Bonsai experiment tracker
- ._hook
- _Block
- build_examples
- _build_digit_table
- chunk_size_samples
- _FakeQwen3ASRModel
- pick_gpu.sh
- pick_gpu_wait.sh
- asr1bit

## God Nodes (most connected - your core abstractions)
1. `Lab notes (append-only)` - 144 edges
2. `BitLinear` - 127 edges
3. `2026-10-10 — Session: Stage 1 on the JIIT A100 cluster` - 50 edges
4. `LSPState` - 42 edges
5. `PackedCheckpoint` - 41 edges
6. `apply_layer_policy()` - 41 edges
7. `main()` - 40 edges
8. `iter_librispeech()` - 39 edges
9. `normalize_text()` - 32 edges
10. `canonical_ternary_codes()` - 30 edges

## Surprising Connections (you probably didn't know these)
- `1. Paths` --references--> `BitLinear`  [INFERRED]
  docs/base3_accuracy_analysis.md → src/asr1bit/bitlinear.py
- `2.1 Stored state` --references--> `BitLinear`  [INFERRED]
  docs/base3_canonical_quantization_report.md → src/asr1bit/bitlinear.py
- `5.4 Remaining A-vs-B difference` --references--> `BitLinear`  [INFERRED]
  docs/base3_canonical_quantization_report.md → src/asr1bit/bitlinear.py
- `Base-3 loader implementation (2026-10-26)` --references--> `BitLinear`  [INFERRED]
  docs/quantization_method_review.md → src/asr1bit/bitlinear.py
- `Base-3 streaming parity result (2026-10-26)` --references--> `BitLinear`  [INFERRED]
  docs/quantization_method_review.md → src/asr1bit/bitlinear.py

## Import Cycles
- None detected.

## Communities (189 total, 33 thin omitted)

### Community 0 - "checkpoint.py"
Cohesion: 0.12
Nodes (16): _as_flat_codes(), base3_bytes(), codes_from_sequence(), pack_ternary_codes(), pack_ternary_digits(), padding_trits(), slot2_bytes(), unpack_ternary_codes() (+8 more)

### Community 1 - "iter_librispeech"
Cohesion: 0.07
Nodes (17): 18:45 — Data cache: first attempt OOM-killed, _hf_audio(), iter_librispeech(), _librispeech_parquet_pattern(), load_audio(), load_manifest(), _select_rows(), _to_mono() (+9 more)

### Community 2 - "data.py"
Cohesion: 0.13
Nodes (31): _assert_close(), BaselineReference, _current_key(), DataIntegrityError, _effective_bits(), EvalResult, _float(), Fp16Reference (+23 more)

### Community 3 - "pathlib"
Cohesion: 0.08
Nodes (8): main(), _iter(), parse_args(), build_b(), build_c(), main(), main(), parse_args()

### Community 4 - "json"
Cohesion: 0.06
Nodes (20): main(), summarize_chunk(), load_json(), main(), sha256_file(), main(), _run(), sha256_file() (+12 more)

### Community 5 - "csv"
Cohesion: 0.10
Nodes (14): analyse(), _first_fire(), main(), _rep_gate(), _sha256(), _load(), main(), _pilot() (+6 more)

### Community 6 - "build_repetition_taxonomy.py"
Cohesion: 0.22
Nodes (9): _diversity(), main(), _periodicity(), _reference_repeat_count(), _trace_evidence(), _approx(), _diverse(), _diversity() (+1 more)

### Community 7 - "ActivationObserver"
Cohesion: 0.17
Nodes (4): ActivationObserver, collect_activation_stats(), test_activation_observer_and_hooks_are_read_only(), test_observer_quantiles_and_empty_state()

### Community 8 - "qat.py"
Cohesion: 0.06
Nodes (23): 2026-10-16 (04:25) — the recovery flat-lines even without SR; LR/optimizer arms decide what could still work, What is done, build_optimizer(), freeze_non_bitlinear(), int4_code_stats(), reinitialize_int4_scales(), scale_stats(), set_activation_quant() (+15 more)

### Community 9 - "torch"
Cohesion: 0.08
Nodes (32): 2026-11-01 — Canonical ternary quantization: B/C parity restored, 2.1 Canonical ternary quantizer, main(), _code_details(), main(), materialize_effective_weights(), canonical_ternary_codes(), canonical_ternary_scale() (+24 more)

### Community 10 - "test_train_sft.py"
Cohesion: 0.16
Nodes (5): collect_streaming_samples(), prompt_tail(), split_result(), StreamingSample, TestPromptTail

### Community 11 - "Lab notes (append-only)"
Cohesion: 0.01
Nodes (134): 2026-09-20 — Colab GPU runtime lost (zero-shot run blocked), 2026-09-20 — Decisive recovery measurement: NOT a clean recovery (bug), 2026-09-20 — Instrumented generation test: forward/objective, not decode path, 2026-09-20 — Stage 0 gate PASSED, 2026-09-20 — Stage 1 QAT run #1 (INVALID), 2026-09-20 — Stage 1 runner stabilized (fp32 / α=1 / features off), 2026-09-20 — Stage 1 stabilized run (AdamW) — STABLE, but naive quant poor, 2026-09-20 — Trigger isolation: 8-bit Adam alone is NOT the trigger (+126 more)

### Community 12 - "BitLinear"
Cohesion: 0.05
Nodes (19): 20:40 — Learnable-scale pathology found and fixed, 3.1 New canonical helpers (`src/asr1bit/quant.py`), A/B/C layer check, Correction decision, Root cause of the streaming discrepancy, B. Implementation audit, TinyQAT, BitLinear (+11 more)

### Community 13 - "test_trainer_rollout.py"
Cohesion: 0.06
Nodes (14): _args(), _FakeInner, _FakeInputs, _FakeProcessor, _FakeTokenizer, _FakeWrapper, _load_trainer(), TestBuildAlignedExamples (+6 more)

### Community 14 - "baseline"
Cohesion: 0.04
Nodes (48): baseline, clean, effective_bits, n, other, other_status, packed_bytes, quantized_layers (+40 more)

### Community 15 - "analyze_base3_loops.py"
Cohesion: 0.14
Nodes (11): _char_loop(), _load(), _loop(), main(), _word_loop(), _bootstrap(), _load(), main() (+3 more)

### Community 16 - "QECController"
Cohesion: 0.09
Nodes (9): hooked_layers(), QECController, relative_output_error(), _Block, _load_trainer(), _Model, TestController, TestRelativeError (+1 more)

### Community 17 - "B-versus-C downstream divergence report"
Cohesion: 0.04
Nodes (43): B-versus-C downstream divergence report, Canonical resolution (2026-11-01), Confirmed root cause, Correction, Decision, Exact cause, First divergence, Hook-localized first divergence (2026-10-30) (+35 more)

### Community 18 - "2026-10-10 — Session: Stage 1 on the JIIT A100 cluster"
Cohesion: 0.05
Nodes (44): 00:30 — FFN-only final tables + shadow-drift pattern, 01:00 — Stage 2a step-500 result + GPU switch (rules R1 again), 01:30 — Stage 2a recovering: 52.8 → 38.0, 02:20 — Stage 2a final: full attention+FFN ternary at 22.6 WER (best yet), 02:45 — Warm-restart extension + second GPU switch (ext → ext2), 03:20 — Stage 2b (binary rollout) + 8k cache launched, 04:10 — Stage 2a complete: 16.2 WER full attention+FFN ternary (headline), 04:15 — Distillation v1: stop behaviour learned (RTF 1.76) but content collapses (448.31) — format conflict fixed, v2 launched (+36 more)

### Community 19 - "guards.py"
Cohesion: 0.13
Nodes (30): 1. Why a stopping policy, not a text guard, 2. Rule under test, 3. Result, 4. Why no GPU validation was launched, 5. What would reopen the branch, 6. Decision, 7. Artifacts, Base-3 EOS-aware stopping policy — design analysis (+22 more)

### Community 20 - "Dataset"
Cohesion: 0.12
Nodes (20): best_candidates(), Dataset, delta_vs_baseline(), summarize(), fig_delta_vs_baseline(), fig_experiment_comparison(), fig_split_tradeoff(), _dot_label() (+12 more)

### Community 21 - "diagnostics.py"
Cohesion: 0.10
Nodes (19): main(), parse_bits(), parse_targets(), allocation_summary(), AllocationPlan, greedy_allocation(), LayerProfile, _sensitivity() (+11 more)

### Community 22 - "Part 3 — The story, in order (what we did, why, what broke)"
Cohesion: 0.06
Nodes (36): 1.1 What is ASR?, 1.2 What is *streaming* ASR, and why is it harder?, 1.3 Why quantize weights at all?, 1.4 The catch, and the project's reason to exist, 1.5 The plan in one picture (stages and gates), 2.1 Models (all Apache-2.0, all Qwen — no R2T2 weights or code are used), 2.2 Data, 2.3 The quantization machinery (`src/asr1bit/quant.py`, `bitlinear.py`) (+28 more)

### Community 23 - "build.py"
Cohesion: 0.08
Nodes (11): build_all(), _manifest_figure(), apply_theme(), fmt_delta(), ordered_unique(), panel_title(), save_figure(), truncate() (+3 more)

### Community 24 - "quantize_ternary"
Cohesion: 0.09
Nodes (7): 2026-10-15 (19:45) — Stochastic rounding implemented (the T2.2 lever, ready for the next QAT run), quantize_binary(), quantize_ternary(), TestBinary, TestDequantize, TestStochasticRounding, TestTernary

### Community 25 - "wer.py"
Cohesion: 0.09
Nodes (16): _latency_summary(), main(), parse_args(), _sha256_file(), main(), parse_args(), main(), parse_args() (+8 more)

### Community 26 - "Quantization method review: native 4-bit QAT vs calibrated PTQ"
Cohesion: 0.06
Nodes (34): 0. Current audit, 1.7B paired 25-step pilot, 1. Method A — native 4-bit QAT, 2. Method A′ — LSQ step-size training (not the first variable), 3. Method B — calibrated post-training quantization (GenPTQ-style), 4-bit storage and codebook audit, 4. Comparison, 5. Selected first tests (+26 more)

### Community 27 - "main"
Cohesion: 0.12
Nodes (8): _commit(), main(), parse_args(), _sha256(), SensitivityAnalyzer, _Model, _run(), TestAnalyzer

### Community 28 - "LSPState"
Cohesion: 0.16
Nodes (11): 0.2.41 – 0.2.46 — Stage 4: the streaming algorithm is freed (2026-10-12..15), 22:20 — WP1 implemented: on-policy streaming SFT + LSP emission (code + tests), 3. What's left (prioritized work packages), 16. Decisions log, Future plan, emit_stable(), flush_lsp(), LSPState (+3 more)

### Community 30 - "ptq/__init__.py"
Cohesion: 0.10
Nodes (13): What improved, load_ptq_plan(), load_ptq_state_dict(), ptq_state_dict(), PTQSpec, replace_ptq_layers(), pack_codes(), unpack_codes() (+5 more)

### Community 31 - "align.py"
Cohesion: 0.09
Nodes (9): 2026-10-12 — T4.1/T4.2 implemented: forced-aligner timestamps + stable-prefix chunk targets; 1.7B rollout fixed twice, main(), parse_args(), align_words(), AlignedWord, alignment_covers(), build_aligned_examples(), TestAlignWords (+1 more)

### Community 32 - "chunk_examples"
Cohesion: 0.14
Nodes (7): 2026-10-12 — Stage-3 OOM chain root-caused (bitsandbytes was missing) + T4.3 wired, chunk_examples(), ChunkExample, interleave_with_ratio(), TestChunkExamples, _word(), TestInterleaveWithRatio

### Community 33 - "quant_pack.py"
Cohesion: 0.13
Nodes (16): int4_codes(), pack_int4_4bit(), pack_int4_codes(), pack_ternary_2bit(), pack_ternary_base3(), pack_ternary_base3_bytes(), pack_ternary_codes(), packed_weight_bytes() (+8 more)

### Community 34 - "apply_layer_policy"
Cohesion: 0.13
Nodes (11): apply_layer_policy(), predicate(), count_bitlinear(), _parent_and_attr(), _resolve_policy(), _FakeASR, _names(), TestDecoderAttnPolicy (+3 more)

### Community 35 - "Next experiments — plan and pre-registration"
Cohesion: 0.07
Nodes (27): 0. Audit and correction, 1. Authoritative baseline, 1. Experiment A — native 4-bit QAT, 2026-10-26 diagnosis closure, 2026-10-26 post-run note: base-3 loader, 2026-10-26 post-run note: base-3 parity failed, 2026-12-01 — activation INT8 arm (last untested precision axis), 2026-12-01 — note: the state-distillation matrix is already complete (+19 more)

### Community 36 - "PackedCheckpoint"
Cohesion: 0.18
Nodes (18): PackedCheckpoint, _rewrite_zip(), test_alias_names_are_preserved_and_loaded(), test_bad_scale_is_rejected(), test_codes_are_from_learned_scale_not_mean(), test_deterministic_serialization(), test_extra_model_state_is_rejected(), __init__() (+10 more)

### Community 37 - "bitlinear.py"
Cohesion: 0.13
Nodes (9): h(), main(), run_one(), stats(), h(), main(), stats(), absmax_quantize_activations() (+1 more)

### Community 38 - "Experiment"
Cohesion: 0.15
Nodes (6): Experiment, _row_label(), _label_for_experiment(), _draw_panel(), fig_streaming_runtime(), _row_color()

### Community 39 - "dataset.py"
Cohesion: 0.11
Nodes (14): 2026-10-20 (05:10) — The silent aligned-corpus cap recurred; properly fixed this time, main(), iter_utterances(), load_utterance_cache(), Utterance, collate(), load_train_utterances(), TestIterUtterances (+6 more)

### Community 40 - "write_packed_checkpoint"
Cohesion: 0.13
Nodes (13): _choose_storage_dtype(), _dtype_from_name(), _dtype_name(), _manifest_entry(), NonTernaryEntry, PackedFormatError, _sha256_bytes(), _tensor_bytes() (+5 more)

### Community 41 - "apply_packed_to_model"
Cohesion: 0.11
Nodes (13): 3.2 Before/after, 2.2 Shared deployment path, 2. One-time loader cost, 3. Canonical code path, main(), main(), PackedSummary, apply_packed_to_model() (+5 more)

### Community 42 - "test_stream.py"
Cohesion: 0.15
Nodes (8): _streamer(), _StubDecoder, TestBuffering, TestChunkSizing, TestFinish, TestLSPWithStreamer, TestPrefixRollback, TestTextRevision

### Community 43 - "stage0.yaml"
Cohesion: 0.09
Nodes (22): backend, datasets, config, split, feasibility, offline, streaming_full, streaming_subsampled (+14 more)

### Community 44 - "Next experiments — results"
Cohesion: 0.09
Nodes (17): 1. Method, 2. Component ranking, 3. Individual layer ranking (top 15, per-layer share of total impact), 4. Precision recommendation, 5. Limitations, 6. Figure, Layer-wise quantization sensitivity — screening report, 1. Status (+9 more)

### Community 45 - "main"
Cohesion: 0.11
Nodes (12): main(), parse_args(), load_checkpoint(), save_checkpoint(), shadow_state(), step_checkpoint_path(), set_precision(), collect_op_examples() (+4 more)

### Community 46 - "pytest"
Cohesion: 0.18
Nodes (13): test_stage5_stubs_raise_until_implemented(), dataset(), test_best_candidate_logic_does_not_crown_a_single_split(), test_current_matrix_values_are_verified(), test_deltas_have_the_expected_signs(), test_gate_and_optional_100_utt_reference(), test_historical_quantization_arms(), test_mixed_other_is_not_run_not_zero() (+5 more)

### Community 47 - "GPU Access on This Cluster"
Cohesion: 0.09
Nodes (21): 1. TL;DR — the shortest path, 2. GPU hardware configuration, 3. Node / system configuration, 4. PBS queue configuration, 5. The three gotchas (this is what wastes everyone's time), 6. Ways to access the GPUs, 7. Helper tools installed for this, 8. Verified evidence (+13 more)

### Community 48 - "run_baseline"
Cohesion: 0.16
Nodes (9): _append_row(), _load_completed(), run_baseline(), _FakeEngine, TestErrors, TestOffline, TestResultsPersistence, TestStreaming (+1 more)

### Community 49 - "ChunkedStreamer"
Cohesion: 0.16
Nodes (5): Stage 0 — Baselines & harness, main(), parse_args(), ASRStreamingState, ChunkedStreamer

### Community 50 - "Figures — the current visual system"
Cohesion: 0.10
Nodes (21): 01 — Baseline versus every candidate, 02 — Accuracy versus packed size, 03 — Clean versus other, 04 — Change relative to baseline, 05 — Quantization and compression, 06 — Training stability, 07 — Runtime and streaming behavior, 08 — Research decision (+13 more)

### Community 51 - "WordsCache"
Cohesion: 0.11
Nodes (5): _find_words_cache(), utts_key(), WordsCache, _FakeProcessor, TestWordsCache

### Community 52 - "normalize_text"
Cohesion: 0.16
Nodes (3): normalize_text(), TestHyphenVariant, TestNormalize

### Community 53 - "run_kaggle_gate.sh"
Cohesion: 0.27
Nodes (19): begin_stage(), collect_artifacts(), commit_artifacts(), die(), log(), main(), on_exit(), parse_args() (+11 more)

### Community 54 - "PTQLinear"
Cohesion: 0.19
Nodes (5): PTQLinear, test_per_group_dequantizes_with_group_scales(), test_ptq_linear_does_not_read_original_weight_after_construction(), test_ptq_linear_is_deterministic_and_state_dict_roundtrips(), test_ptq_linear_matches_fixed_dequantization_and_bias()

### Community 55 - "apply_mixed_precision"
Cohesion: 0.18
Nodes (7): apply_mixed_precision(), _Block, _FakeASR, _k_names(), _load(), TestCli, TestMixedPolicy

### Community 56 - "examples.py"
Cohesion: 0.14
Nodes (4): clean_stream_text(), is_degenerate(), alignment_key(), TestDegenerateDetection

### Community 57 - "base.yaml"
Cohesion: 0.11
Nodes (18): eval, chunk_sizes_ms, datasets, language, model, aligner, student, teacher (+10 more)

### Community 58 - "Any"
Cohesion: 0.17
Nodes (11): 03:45 — WP1 phase 1 negative (920.55 WER); root cause found; switched to teacher distillation, build_transformers_batch_decode_fn(), decode_batch(), build_transformers_batch_generate_fn(), generate_batch(), build_transformers_decode_fn(), decode_fn(), offline_transcribe() (+3 more)

### Community 59 - "rollback_prefix"
Cohesion: 0.14
Nodes (5): rollback_prefix(), TokenCodec, WhitespaceTokenCodec, _ByteCodec, TestRollbackPrefixFunction

### Community 60 - "replace.py"
Cohesion: 0.15
Nodes (9): aggregate_by_component(), LayerSensitivity, component_of(), _decoder_attn(), _decoder_attn_ffn(), _decoder_ffn(), _is_encoder(), _policy_for() (+1 more)

### Community 61 - "TestCollectStreamingSamples"
Cohesion: 0.21
Nodes (3): _ScriptedBatchDecoder, TestCollectStreamingSamples, _tone()

### Community 62 - "capture_run"
Cohesion: 0.14
Nodes (10): 2026-10-18 (08:10) — Stage B's first guardrail: the deeper base transfers to streaming, capture_run(), post(), hook(), pre(), hook(), _stats(), _tensor_view() (+2 more)

### Community 63 - "diag_generation.py"
Cohesion: 0.16
Nodes (8): flip_count(), greedy_text(), main(), parse_args(), quant_signature(), QuantInstrument, run_condition(), teacher_forced()

### Community 64 - "test_ptq.py"
Cohesion: 0.14
Nodes (9): CalibrationSpec, select_calibration_indices(), _grouped(), quantize_weight(), relative_error(), test_calibration_indices_are_deterministic_and_disjoint(), test_four_bit_affine_uses_sixteen_levels(), test_per_channel_is_no_worse_than_per_tensor_on_scaled_rows() (+1 more)

### Community 65 - "text.py"
Cohesion: 0.15
Nodes (5): collapse_whitespace(), remove_punctuation(), split_hyphens(), to_lowercase(), TestBuildingBlocks

### Community 66 - "compare_wer.py"
Cohesion: 0.18
Nodes (7): condition(), edit_distance(), main(), per_utterance(), wer(), select_subsample(), TestSelectSubsample

### Community 67 - "stage0_runs"
Cohesion: 0.21
Nodes (4): filter_runs(), stage0_runs(), TestFilterRuns, TestStage0Plan

### Community 68 - "stream_transcribe_portable"
Cohesion: 0.16
Nodes (6): stream_transcribe_portable(), _FakeTransformersModel, TestBuildTransformersBatchDecodeFn, TestBuildTransformersBatchGenerateFn, TestBuildTransformersDecodeFn, TestPortableStreaming

### Community 69 - "build_onpolicy_examples"
Cohesion: 0.26
Nodes (3): build_onpolicy_examples(), TestBuildOnpolicyExamples, TestDegenerateFilter

### Community 70 - "gold_coverage"
Cohesion: 0.20
Nodes (3): gold_coverage(), TestGoldCoverage, key()

### Community 71 - "Activity log (append-only)"
Cohesion: 0.12
Nodes (16): 2026-10-20 (05:10) — aligned17b12 relaunched after fixing the silent aligned-n cap, 2026-10-20 (18:55) — PROMOTION (1.7B line): aligned17b12/step1600 = 15.15 clean / 18.98 other, 2026-10-20 (22:55) — LAUNCH: aligned17b13 (aligned-n 12 000, one variable from the line-best), 2026-10-21 (16:55) — LAUNCH: aligned17b14 (mix-frac 0.5 → 0.4, one variable from the line-best), 2026-10-22 (02:50) — LAUNCH: aligned17b15 (6 000 steps, line-best recipe; chained across walltime), 2026-10-22 (13:25) — LAUNCH: aligned17b16 (LR 1.25e-6, one variable from the line-best), 2026-10-22 (23:20) — LAUNCH: aligned17b17 (quantizer-side ablation: FFN-only 1.58-bit, attention fp16), 2026-11-04 — near-periodic/EOS repetition research (NO-GO on promotion) (+8 more)

### Community 72 - "Base-3 ternary ASR: complete research report"
Cohesion: 0.12
Nodes (15): 1. Executive summary, 2.3 Packed format, 2.4 Loader optimization, 2. What was implemented, 3. Canonical A/B/C parity, 4. Accuracy, 5. Compression, 6. Runtime, memory, streaming (+7 more)

### Community 73 - "Base-3 streaming robustness: near-periodic and EOS-aware repetition research"
Cohesion: 0.12
Nodes (15): 10. Recommended next direction, 11. Artifacts, 1. Frozen state, 2. Failure taxonomy, 3. Token-level causal analysis, 4. Candidate detectors, 5. WER/CER results, 6. Chunk-size behavior (+7 more)

### Community 74 - "Bonsai-inspired quantization — final report"
Cohesion: 0.13
Nodes (13): A. Research findings (cited), Bonsai-inspired quantization — final report, C2. Training experiments in flight (queued, not yet results), C. Real-weight diagnostics — 1.7B, 35 matrices (5 layers × 7 projections), D. Training results, E. 2-bit comparison, F. Deployment measurements, G. Reproducibility (+5 more)

### Community 75 - "Current figures"
Cohesion: 0.12
Nodes (16): 01 — Experiment comparison, 02 — Accuracy versus packed checkpoint size, 03 — Clean versus other trade-off, 04 — ΔWER relative to baseline, 05 — Quantization and compression, 06 — Training stability, 07 — Runtime and streaming behavior, 08 — Research decision (+8 more)

### Community 76 - "ASR-1-bit-Qwen: 1-Bit Streaming ASR (Qwen-only)"
Cohesion: 0.12
Nodes (15): 10. Key interfaces (locked), 11. Evaluation protocol, 12. Risks & mitigations, 13. Version control, 14. Open questions, 15. References, 1. Goal, 2. Non-goals (+7 more)

### Community 77 - "environment_report"
Cohesion: 0.14
Nodes (4): QwenEngine, WERReport, environment_report(), TestEnvironmentReport

### Community 78 - "analyze_layer_sensitivity.py"
Cohesion: 0.18
Nodes (5): _payload(), _run(), test_comparator_fails_on_hypothesis_or_id_mismatch(), test_comparator_fails_on_protocol_mismatch(), test_comparator_passes_identical_outputs()

### Community 79 - "main"
Cohesion: 0.17
Nodes (6): main(), parse_args(), coverage_fraction(), estimate_wall_seconds(), recommend_subsample(), TestThroughput

### Community 80 - "check_finite_grads"
Cohesion: 0.19
Nodes (7): 0.2.1 – 0.2.10 — Stage 1 (BitLinear + QAT) work-in-progress, 2026-09-20 — Stage 1 STE correctness tests (PASS), Debug phase (2026-09-20) — root cause narrowed, check_finite_grads(), grad_norms(), TestSteCapability, TestGradDiagnostics

### Community 81 - "Base-3 reproducibility record"
Cohesion: 0.13
Nodes (14): 10. Determinism notes, 1. Environment, 2. Frozen hashes, 4. Build the canonical artifact, 5. Canonical tensor verification, 6. Test suite, 7. GPU evaluation, 8. Analysis (+6 more)

### Community 82 - "Streaming robustness validation: near-periodic and EOS-aware guards"
Cohesion: 0.13
Nodes (14): 10. Promotion decision, 11. Recommended next research direction, 12. Provenance, 1. Evidence split and manifests, 2. Failure taxonomy, 3. Detectors and preregistered thresholds, 4. Offline detector comparison, 5. Online dev-50, 320 ms (+6 more)

### Community 83 - "manifest.json"
Cohesion: 0.14
Nodes (13): baseline_100, best_clean, best_joint, best_other, figures, gate, clean, other (+5 more)

### Community 84 - "Kaggle setup — Stage 0 baseline & T0.0 spike"
Cohesion: 0.14
Nodes (13): Artifacts are collected on exit (even on failure), Automated gate (recommended), Cell 1 — get the code, Cell 2 — install the vLLM backend (nightly, per Qwen docs), Cell 2b — cache the models (do not re-download every session), Cell 3 — T0.0 go/no-go spike, Cell 4 — throughput probe (before the matrix), Cell 5 — Stage 0 baseline matrix (+5 more)

### Community 85 - "build_distill_examples"
Cohesion: 0.33
Nodes (3): 2026-10-12 — Distillation v1: the stop transfers; the output *format* did not. Metadata conflict found., build_distill_examples(), TestDistillExamples

### Community 86 - "Quantization research decision — 4-bit QAT and calibrated PTQ"
Cohesion: 0.14
Nodes (14): 2026-10-26 addendum: base-3 packed loader, 2026-10-26 addendum: base-3 streaming parity FAILED, 2026-10-26 addendum: cause confirmed; no safe correction under constraints, 2026-11-01 addendum: canonical B/C parity, 2026-12-01 addendum: INT4 full arm and calibrated PTQ measured — both NO-GO, All genuinely executed official comparisons, Artifacts, Decision (+6 more)

### Community 87 - "Base-3 accuracy analysis"
Cohesion: 0.15
Nodes (12): 100-utterance clean outlier (important), 100-utterance other (complete), 1. Paths, 250-utterance clean (complete), 2. Metrics, 3. Phase 1 — same-GPU A/B/C, 50 clean + 50 other, 4. Phase 2 — extended evaluations, 5. Reference points (not new results) (+4 more)

### Community 88 - "Strategy B completion report"
Cohesion: 0.15
Nodes (12): Accuracy, Decision, GPU code audit, Hook localization, Numerical diagnostics, Objective and setup, Pairwise transcript agreement, Runtime and memory (+4 more)

### Community 89 - "analyze_base3_eval.py"
Cohesion: 0.35
Nodes (8): _aggregate(), _char_stats(), _load(), main(), _normalized(), _paired_bootstrap(), _pairwise(), _word_stats()

### Community 90 - "chunk_latency_stats"
Cohesion: 0.19
Nodes (4): chunk_latency_stats(), rtf(), TestChunkLatencyStats, TestRtf

### Community 92 - "rollout_onpolicy_examples"
Cohesion: 0.19
Nodes (4): build_op_keep(), rollout_onpolicy_examples(), select_evenly(), TestSelectEvenly

### Community 93 - "_FakeInputs"
Cohesion: 0.15
Nodes (3): _FakeInner, _FakeInputs, _FakeProcessor

### Community 95 - "Final research report — accuracy-compression recovery experiments"
Cohesion: 0.17
Nodes (12): 10. Recommended next step (materially different), 11. Figures, 1. Executive summary, 2. Baseline audit, 3. Experiment results, 4. Sensitivity findings, 5. Why the mixed candidate failed, 6. Compression and efficiency (+4 more)

### Community 96 - "Project status — ASR-1-bit-Qwen"
Cohesion: 0.17
Nodes (12): 2026-12-01 — final consolidation (research line closed), Current 1.7B figures, Historical 0.6B context, Project status — ASR-1-bit-Qwen, Reproduce, Roadmap status, Streaming evaluation (320 ms) — status and findings, Streaming matrix — aligned-targets recipe (2026-10-13, tag `0.2.42`) (+4 more)

### Community 97 - "diag_quant_error.py"
Cohesion: 0.26
Nodes (6): is_decoder_projection(), main(), measure(), parse_args(), rel_error(), resolve_safetensors()

### Community 98 - "distillation_loss"
Cohesion: 0.31
Nodes (3): 0.2.11 – 0.2.28 — Stage 1 continued on the JIIT A100 cluster (2026-10-10), distillation_loss(), TestDistillationLoss

### Community 99 - "truncate_trailing_loop"
Cohesion: 0.29
Nodes (4): 09:30 — Scheduled check: binary floor found, v4 killed, LSP loop policy implemented and **confirmed (144.60)**, 2026-10-12 — Loop truncation at emission: the biggest single win (278 → 144.6); binary hits a 10.7 floor, truncate_trailing_loop(), TestTruncateTrailingLoop

### Community 100 - "Same-GPU A/B/C diagnostic report"
Cohesion: 0.18
Nodes (10): Accuracy on the same GPU, Artifacts, Command, Decision, First divergence, Follow-up code audit, Hook-localized first B/C divergence, Layer-2 q_proj isolation (+2 more)

### Community 101 - "Phases"
Cohesion: 0.18
Nodes (10): Extensive research plan — streaming ASR with the least WER (2026-12-01), Interim status — 2026-12-01 (R0/R1 done, R2 closed, R4 clean done), Phases, R0 — Re-measure the frontier (cheap, ~1 h GPU), R1 — Streaming recipe micro-sweeps (~6 h, parallel), R2 — Fill the storage→WER frontier (~2 h GPU), R3 — Training-side, only on signal, R4 — Full-split confirmation and promotion (+2 more)

### Community 102 - "GPU access guide — JIIT cluster (`jiit-gpu01`)"
Cohesion: 0.18
Nodes (10): 1. Hardware & scheduler, 2. How to run work (in order of reliability), 3. Choosing a GPU, 4. Node-local staging (`/tmp/asr1bit`), 5. Known gotchas, 6. Environment, A. Batch jobs — **recommended, use this by default**, B. Interactive session helper (`gpu-send` / `gpu-run`) — currently DEAD (+2 more)

### Community 103 - "QEC experiment — pre-registered plan and results"
Cohesion: 0.18
Nodes (9): 1. Hypothesis, 2. Control, 3. Configuration (single variable: `--qec-weight`), 4. Evaluation protocol, 5. Numerical / resource safety (pilot), 6. GPU budget and checkpoints, 7. Criteria (fixed), 9. Experiment 2 — precision co-training (pre-registered) (+1 more)

### Community 104 - "Streaming-state distillation — controlled results"
Cohesion: 0.18
Nodes (9): 1. Setup, 2. Step-1600 results (primary state, 50 utts), 3. Paired bootstrap (50 utts, 10 000 resamples, seed 0), 4. 100-utterance paired confirmation (F vs control), 5. State selection is load-bearing (again), 6. Training stability and loss components, 7. Interpretation, 8. Limitations (+1 more)

### Community 105 - "Visualization audit and redesign"
Cohesion: 0.18
Nodes (11): 10. Final assessment, 1. What existed, 2. Problems found, 3. What was redesigned, replaced, or removed, 4. Scientific verification, 5. Before and after, 6. New code structure, 7. Tests, lint and render checks (+3 more)

### Community 106 - ".read_ternary"
Cohesion: 0.22
Nodes (3): main(), stats(), TernaryEntry

### Community 107 - "install_fast_tokenizer.py"
Cohesion: 0.25
Nodes (3): main(), parse_args(), resolve_dir()

### Community 108 - "main"
Cohesion: 0.18
Nodes (7): _free_cuda(), main(), parse_args(), run_id(), _write_summary(), max_new_tokens_for_mode(), test_max_new_tokens_for_mode()

### Community 109 - "TokenizerCodec"
Cohesion: 0.24
Nodes (3): TokenizerCodec, _FakeTokenizer, TestTokenizerCodec

### Community 110 - ".update"
Cohesion: 0.24
Nodes (3): common_prefix_len(), word_safe_cut(), TestWordSafeCut

### Community 111 - "conftest.py"
Cohesion: 0.22
Nodes (3): sample_rate(), sine_wave(), write_wav()

### Community 112 - "_FakeOfficialModel"
Cohesion: 0.18
Nodes (3): _FakeOfficialModel, TestDispatch, TestOfficialStreaming

### Community 113 - "EOS termination and streaming loop research"
Cohesion: 0.20
Nodes (9): 1. What was measured, 2. A vs B/C termination, 3. Near-tie causal chain, 4. Chunk/rollback state, 5. Candidate B — EOS-transition-aware guard, 6. Candidate C — decoder-state-aware guard, 7. Candidate D — combined, 8. Limitations (+1 more)

### Community 114 - "Base-3 B/C layer-2 q_proj isolation report"
Cohesion: 0.20
Nodes (9): 1. Method, 2. Confirmed equalities, 3. First reproducible numerical divergence, 4. Candidate explanations, 5. Downstream impact, 6. Remaining uncertainties, 7. Recommendation, Base-3 B/C layer-2 q_proj isolation report (+1 more)

### Community 115 - "Quantization recovery research — reducing ternary damage in streaming ASR"
Cohesion: 0.20
Nodes (10): 1.1 The control, 1.2 Closed experiments (official evaluations only), 1.3 Discrepancy note, 1. Audit of the committed evidence, 3. Selection, 4. Compute and evaluation policy, 5. Result and decision, 6.1 CT result (+2 more)

### Community 116 - "compare_bc_qproj_same_process.py"
Cohesion: 0.42
Nodes (5): capture_forward(), h(), main(), stats(), summarize()

### Community 118 - "Changelog / checkpoints"
Cohesion: 0.22
Nodes (8): 0.1.0 — Repo scaffold + project plan, 0.1.1 — Stage 0 plan corrections, 0.1.2 – 0.1.17 — Stage 0 implementation & gate-runner hardening, 0.2.0 — Stage 0 gate passed, 0.2.49 — aligned-words cache, checkpoint-cadence fix (2026-10-19), 0.2.50 — 2026-10-20, Changelog / checkpoints, Checkpoint map

### Community 119 - "Base-3 ablation studies"
Cohesion: 0.22
Nodes (8): A1 — Canonical vs legacy FP32 quantization, A2 — Base-3 vs 2-bit slot packing, A3 — Table-driven Base-3 decoding, A4 — Chunk size 160 / 320 / 1000 ms, A5 — A/B/C inference semantics, A6 — Prior precision/config ablations (not rerun), Ablation acceptance summary, Base-3 ablation studies

### Community 120 - "Base-3 compression analysis"
Cohesion: 0.22
Nodes (8): 1. Headline, 2. Where the bytes go, 3. Is Base-3 packing near its limit?, 4. Comparison with the existing 2-bit implementation, 5. What could reduce storage further (not implemented), 6. Acceptance decision, 7. Reproduce, Base-3 compression analysis

### Community 121 - "Base-3 final validation report"
Cohesion: 0.22
Nodes (8): 1. Frozen hashes, 2. Canonical code and weight parity, 3. Problematic index, 4. Loader, 5. Tests and lint, 6. Accuracy and inference, 7. Reproduce, Base-3 final validation report

### Community 122 - "Base-3 repetition-loop robustness"
Cohesion: 0.22
Nodes (8): 1. Method, 2. Loop incidence by evaluation, 3. Loop contribution to corpus WER, 4. Dominant loop examples, 6. Mechanism questions and status, 7. Preliminary interpretation, Base-3 repetition-loop robustness, Exact-period LSP truncation misses noisy loops

### Community 123 - "Near-periodic repetition detection"
Cohesion: 0.22
Nodes (8): 1. Exact-period baseline, 2. Approximate periodicity, 3. Diversity/compression baseline, 4. Onset problem, 5. Candidate detectors, 6. Detector rules (pre-registered for online screening), 7. Open questions for online validation, Near-periodic repetition detection

### Community 124 - "Base-3 Strategy A/B report"
Cohesion: 0.22
Nodes (8): Base-3 Strategy A/B report, Confirmed numerical cause, Decision and next action, Executive summary, Runtime and memory (C path), Strategy A accounting, Strategy B semantics, Tests and artifacts

### Community 125 - "Dream-RSI — one-page reference note"
Cohesion: 0.22
Nodes (8): Dream-RSI — one-page reference note, Empirical findings, Limits, Mechanics worth stealing, Practical takeaway (even without the full loop), The core idea, The loop (recursive), When it applies / when it doesn't

### Community 126 - "Handoff — ASR-1-bit-Qwen (for the next agent/developer)"
Cohesion: 0.22
Nodes (9): 0. Latest session (2026-10-12 → 10-13) — WP1 streaming SOLVED at the recipe level: 12.92 clean / 20.00 other, zero loops, 1. Where the project stands (30-second version), 2. The recipe that works (copy-paste ready), 4. Assets map, 5. GPU access (quick reference), 6. Pitfalls learned (read before running), 7. Reproduce the headline numbers, 8. Session history (where to read more) (+1 more)

### Community 127 - "Quantization pilot results — INT4 and calibrated PTQ"
Cohesion: 0.22
Nodes (8): 1. INT4 100-step pilot (jobs 12894/12895), 2. Full INT4 2 000-step run and state sweep (jobs 17140/17141), 3. Calibrated 2.5-bit PTQ official evaluation (job 17137), 4. Path validation: 4-bit and 8-bit controls, 5. Decisions, 6. Job ledger, 7. Artifacts, Quantization pilot results — INT4 and calibrated PTQ

### Community 128 - "Research consolidation — ASR-1-bit-Qwen (2026-12-01)"
Cohesion: 0.22
Nodes (9): 1. Final result, 2. The complete measured matrix, 3. Why each family failed, 4. The gap, quantified, 5. What would be needed (not launched), 6. Reproduction and provenance, 7. Tooling caveat, 8. Decision (+1 more)

### Community 129 - "Stage 1 results — A100 session (2026-10-10)"
Cohesion: 0.22
Nodes (9): Findings (2026-10-10), Infrastructure fixes (see `docs/LAB_NOTES.md`), Interpretation, Loss controllability (single-utterance memorization, 600 steps, lr 1e-3), Next steps (Stage 2 priorities), Quantizer audit (`scripts/diag_quant_error.py`), Real-data QAT runs (4 000 train.100 utts, fixed 50-utt test-clean eval), Stage 1 results — A100 session (2026-10-10) (+1 more)

### Community 130 - "Streaming-state distillation — design (implemented, pre-registered)"
Cohesion: 0.22
Nodes (9): Acceptance criteria (fixed before results), Deliverables, Hypothesis, Loss, Pre-registered experiment matrix (seven arms), Required tests (all implemented in `tests/test_state_distill.py`), Risks and controls, Streaming-state distillation — design (implemented, pre-registered) (+1 more)

### Community 132 - "Rules — ASR-1-bit-Qwen (binding for agents and developers)"
Cohesion: 0.22
Nodes (8): R1 — GPU selection: never wait, always switch, R2 — Always report ETAs, R3 — Keep the activity log, R4 — Git and GitHub, R5 — Cluster resource etiquette (JIIT PBS), R6 — Environment gotchas (verified on `jiit-gpu01`), R7 — Project conventions, Rules — ASR-1-bit-Qwen (binding for agents and developers)

### Community 133 - "_run_case"
Cohesion: 0.33
Nodes (7): _find_utterances(), _load_path(), main(), parse_args(), _run_case(), decode_fn(), _token_loop()

### Community 135 - "Base-3 inference performance"
Cohesion: 0.25
Nodes (7): 1. Controlled A/B/C runtime, 3. Where the time goes, 4. Memory, 5. Streaming latency, 6. Optimization decision, 7. Reproduce, Base-3 inference performance

### Community 136 - "5. Token-level mechanism (320 ms trace)"
Cohesion: 0.25
Nodes (8): 5. Token-level mechanism (320 ms trace), Chunk boundary / decoder state, Chunk-size trace (full 160/320/1000 run, job `14111`), Decoding intervention: no-repeat n-gram 4 is a split trade-off, Decoding intervention: repetition penalty 1.1 is harmful, Emission intervention: diversity guard, Near-tie divergence and EOS collapse, Robustness decision

### Community 137 - "Base-3 repetition failure taxonomy"
Cohesion: 0.25
Nodes (7): 1. Definitions, 2. Counts, 3. Trace-backed failures, 4. Legitimate repeated speech, 5. Detection implications, 6. Limitations, Base-3 repetition failure taxonomy

### Community 138 - "Code guide — how this repository is organised and how to keep it readable"
Cohesion: 0.25
Nodes (8): 1. The five rules, 2. Where everything lives, 3. Commenting style used across the codebase, 4. How to split a too-large file safely (the recipe used here), 5. Telemetry every run must emit, 6. Repo hygiene — what must never be committed, 7. Documentation duties (non-negotiable), Code guide — how this repository is organised and how to keep it readable

### Community 139 - "Experiment manifest (Phase 0 baseline)"
Cohesion: 0.25
Nodes (7): b17 (Phase 1/2 subject), Baseline run (the reference to beat), Environment, Evaluation protocol (unchanged; do not tune against it), Experiment manifest (Phase 0 baseline), Reference points (verified against committed records), Run inventory (1.7B Stage-B lineage)

### Community 140 - "make_sft_labels"
Cohesion: 0.36
Nodes (3): 2026-09-20 — Masking verified + per-projection sensitivity, make_sft_labels(), TestMakeSftLabels

### Community 141 - "8. Results"
Cohesion: 0.25
Nodes (8): 8.1 Pilot (job 12705), 8.2 Full run (job 12706), 8.3 Official evaluation (50 utts, official prefix algorithm, 320 ms), 8.4 Verdict, 8.5 Why it failed (hypothesis-level, not implementation), 8.6 Compression and runtime, 8.7 Next justified step (not run here), 8. Results

### Community 142 - "Research decision"
Cohesion: 0.25
Nodes (8): Best measured candidate, Binary QAT, Bonsai techniques, Current baseline, Failed approaches (all measured on the official harness), Next recommended experiment, Research decision, Visual summary

### Community 143 - "Stage 1 results (T1.4/T1.5) — gate NOT met"
Cohesion: 0.25
Nodes (8): Colab run (env), Decisions, Decisive recovery measurement (2026-09-20) — bug, not recovery, Instrumented generation test (2026-09-20) — forward/objective bug, Masking verified + per-projection sensitivity (2026-09-20), Next steps, Result (INVALID), Stage 1 results (T1.4/T1.5) — gate NOT met

### Community 144 - "audit_int4_scales.py"
Cohesion: 0.50
Nodes (4): _int4(), main(), _rel_error(), _sample()

### Community 145 - "diag_projection.py"
Cohesion: 0.39
Nodes (5): greedy_wer(), main(), parse_args(), set_alpha_by_projection(), teacher_forced()

### Community 146 - "export.py"
Cohesion: 0.25
Nodes (3): export_gguf(), pack_binary(), pack_ternary()

### Community 150 - "training.py"
Cohesion: 0.32
Nodes (3): TrainingRun, _draw_run(), _rolling_median()

### Community 151 - "Activation-INT8 arm — results"
Cohesion: 0.29
Nodes (6): Activation-INT8 arm — results, Artifacts, Official 50-utt sweep (320 ms, LSP on), Setup, Training, Verdict

### Community 152 - "Bonsai 2 — primary-source research notes"
Cohesion: 0.29
Nodes (6): Answers to the brief's questions, Bonsai 2 — primary-source research notes, Documented facts, Limitations of this evidence, Sources, Why this matters for our project

### Community 153 - "9. Staged plan"
Cohesion: 0.29
Nodes (7): 9. Staged plan, Stage 1 — BitLinear + QAT on 0.6B, Stage 2 — Accuracy recovery, Stage 3 — Scale to 1.7B, Stage 4 — Streaming parity (R2T2 method replacement), Stage 5 — Edge deployment, Stage 6 — Evaluation & writeup

### Community 154 - "Stage 3 — scaling to the 1.7B (results)"
Cohesion: 0.29
Nodes (7): 1. The offline base's trajectory (every run, from the logs), 2. The streaming side (official algorithm, 320 ms, 50 utts), 3.bis The dose-response — and where it reverses, 3. The recipes that got here (and the failures, with numbers), 4. Honest gate status, 5. Reproduce, Stage 3 — scaling to the 1.7B (results)

### Community 155 - "Stage 4 — streaming results (official Qwen3-ASR prefix algorithm)"
Cohesion: 0.29
Nodes (6): 2026-10-19 — a split promotion, Full trajectory (every quantized streaming evaluation on disk), Headline: the promoted recipe, Reproduction, Stage 4 — streaming results (official Qwen3-ASR prefix algorithm), What moved the number

### Community 156 - "compare_streaming_parity.py"
Cohesion: 0.38
Nodes (3): _condition(), _load(), main()

### Community 158 - "b17 diagnostic report — FFN-only quantization (attention fp16)"
Cohesion: 0.33
Nodes (5): 1. What is actually broken, 2. What is not broken, 3. Classification, 4. Actions taken, b17 diagnostic report — FFN-only quantization (attention fp16)

### Community 159 - "Experiment audit — authoritative record"
Cohesion: 0.33
Nodes (5): Discrepancies worth recording, Experiment audit — authoritative record, Invalid / superseded, Pending, Verified status

### Community 160 - "10. Experiment 2 results (co-training)"
Cohesion: 0.33
Nodes (6): 10.1 Pilot and run, 10.2 Official evaluation (job 12725, 50 utts, 320 ms), 10.3 Verdict, 10.4 Why it failed, 10.5 Next justified step, 10. Experiment 2 results (co-training)

### Community 161 - "2. Hypotheses for reducing ternary damage"
Cohesion: 0.33
Nodes (6): 2. Hypotheses for reducing ternary damage, H1 — Output-aware quantization-error compensation (QEC), H2 — Soft/annealed ternary quantizer, H3 — Precision co-training schedule, H4 — Per-output-channel scales / selective precision with retraining, H5 — Stochastic rounding

### Community 166 - "HistoricalArm"
Cohesion: 0.33
Nodes (3): best_single_split_historical(), HistoricalArm, _label_for_historical()

### Community 168 - "Teacher-anchor audit (Phase 6, first task)"
Cohesion: 0.40
Nodes (4): Proposed minimal extension (not yet implemented), Teacher-anchor audit (Phase 6, first task), What exists today, What is missing

### Community 169 - "Local CPU normalizer validation (transformers backend, offline)"
Cohesion: 0.40
Nodes (4): Local CPU normalizer validation (transformers backend, offline), Primary metric baselines (fp16) and locked `X`, Stage 0 gate results, Stage 0 results

### Community 173 - "Bonsai experiment tracker"
Cohesion: 0.50
Nodes (3): Bonsai experiment tracker, Dependencies, Resources

## Knowledge Gaps
- **4 isolated node(s):** `asr1bit`, `PYTHONPATH`, `VLLM_ATTENTION_BACKEND`, `VLLM_USE_FLASHINFER_SAMPLER`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1503 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **33 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `BitLinear` connect `BitLinear` to `checkpoint.py`, `json`, `qat.py`, `torch`, `QECController`, `B-versus-C downstream divergence report`, `diag_projection.py`, `wer.py`, `Quantization method review: native 4-bit QAT vs calibrated PTQ`, `main`, `LSPState`, `apply_layer_policy`, `PackedCheckpoint`, `bitlinear.py`, `TestStochasticRounding`, `write_packed_checkpoint`, `apply_packed_to_model`, `main`, `._hook`, `_Block`, `apply_mixed_precision`, `replace.py`, `diag_generation.py`, `Bonsai-inspired quantization — final report`, `check_finite_grads`, `Base-3 accuracy analysis`?**
  _High betweenness centrality (0.128) - this node is a cross-community bridge._
- **Are the 76 inferred relationships involving `BitLinear` (e.g. with `0.2.41 – 0.2.46 — Stage 4: the streaming algorithm is freed (2026-10-12..15)` and `1. Paths`) actually correct?**
  _`BitLinear` has 76 INFERRED edges - model-reasoned connections that need verification._
- **What connects `asr1bit`, `PYTHONPATH`, `VLLM_ATTENTION_BACKEND` to the rest of the system?**
  _4 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `checkpoint.py` be split into smaller, more focused modules?**
  _Cohesion score 0.11861861861861862 - nodes in this community are weakly interconnected._
- **Why does `Lab notes (append-only)` connect `Lab notes (append-only)` to `chunk_examples`, `truncate_trailing_loop`, `dataset.py`, `qat.py`, `make_sft_labels`, `check_finite_grads`, `build_distill_examples`, `quantize_ternary`, `capture_run`, `README.md`, `align.py`?**
  _High betweenness centrality (0.094) - this node is a cross-community bridge._
- **Should `iter_librispeech` be split into smaller, more focused modules?**
  _Cohesion score 0.0693815987933635 - nodes in this community are weakly interconnected._
- **Why does `main()` connect `main` to `iter_librispeech`, `pathlib`, `cotrain_alpha`, `qat.py`, `QECController`, `progressive_alpha`, `wer.py`, `align.py`, `chunk_examples`, `apply_layer_policy`, `quantization_delay_alpha`, `dataset.py`, `build_examples`, `WordsCache`, `apply_mixed_precision`, `capture_run`, `check_finite_grads`, `rollout_onpolicy_examples`, `distillation_loss`?**
  _High betweenness centrality (0.057) - this node is a cross-community bridge._