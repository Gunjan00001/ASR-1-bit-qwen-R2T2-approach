# Extensive research plan — streaming ASR with the least WER (2026-12-01)

**Goal:** measure and improve the storage→WER frontier of streaming ASR at
320 ms, with full-split confirmation for the winner. Success is a lower
full-split C WER than the current best measured pair, with every point
reproducible.

**Context.** Every precision axis (binary/ternary/int4/2-bit/g64/PTQ 2.5/PTQ
4-bit/activation INT8) and every objective/guard (co-training, mixed k-fp16,
QEC, Hadamard, state distillation, text/EOS guards) has a measured verdict.
The retained ternary baseline is 15.15/18.98 at 50 utt (17.02/22.88 full C).
The gap to fp16 (2.24/4.61) is quantization damage.

## Three under-exploited facts driving the plan

1. **PTQ 8-bit is near-fp16 and was never evaluated properly.** The 2.5-bit
   plan collapsed because 119/196 layers were at 2 bits; the 8-bit control
   measured 5.10 WER / 1.41 CER / 0 loops on n=5. Size ≈ 3.29 GB (3% under
   fp16) — not compression, but the best packaged WER so far.
2. **The frontier is cliff-shaped and untested between 2.2 and 3.3 GB.**
   Ternary 2.23 GB → 15 WER; per-channel 4-bit PTQ 2.42 GB → collapse;
   8-bit 3.29 GB → ~5. **Per-group scales at 4-bit** (the bonsai g64 rejection
   was ternary levels, not 4-bit levels) is the missing experiment.
3. **The 0.6B quantized line beats the 1.7B quantized line.** 0.6B ternary
   9.96 clean / 18.98 other vs 1.7B 15.15/18.98, and it is ~3× cheaper to run.
   Its best states have never been full-split evaluated.

## Phases

### R0 — Re-measure the frontier (cheap, ~1 h GPU)
- Official 50-utt clean+other of the **PTQ 8-bit** plan.
- Official 50-utt clean+other of the **0.6B best states** (`aligned8/step1000`,
  `aligned5/step1000`).
- Gate: if 8-bit is ≥ ~6 WER or the 0.6B does not reproduce, record and move on.

### R1 — Streaming recipe micro-sweeps (~6 h, parallel)
On the best model from R0: chunk_ms ∈ {240, 480}; `unfixed_token_num` ∈ {3, 8};
`max_new_tokens` ∈ {16, 64}; LSP margin ∈ {2, 5}. 50-utt clean+other each,
paired bootstrap; 100-utt confirmation for any winner. The +5.3
streaming-vs-offline gap is the second-largest lever.

### R2 — Fill the storage→WER frontier (~2 h GPU)
Per-group PTQ at 4-bit g32/g64 and 3-bit g32 (the quantizer and allocator
already support `per_group`), 50-utt sweep. If a point lands between ternary and
8-bit, give it a short QAT polish and re-evaluate.

### R3 — Training-side, only on signal
- 0.6B with the full 28.5k cache + state sweep.
- Prefix-state supervision (the one objective flagged untested), 0.6B first.

### R4 — Full-split confirmation and promotion
Full clean/other at 320 ms for the winner(s); promote only on both-splits
improvement with paired CIs. Estimated: 8-bit PTQ ≈ 19 h/split (slow
dequant path), 0.6B ≈ 4–5 h/split.

## Rules

Pre-register each arm, tune on dev only, paired bootstrap CIs, preserve
negative results, log to `logs/qwen-asr/`, update `docs/experiment_results.csv`
and ACTIVITY_LOG, commit and push each phase. Do not modify the frozen
canonical artifact or checkpoint.

## Interim status — 2026-12-01 (R0/R1 done, R2 closed, R4 clean done)

| point | clean | other | size | RTF |
|---|---:|---:|---:|---:|
| ternary b12 @320 | 15.15 | 18.98 | 2.23 GB | 2.87 |
| 0.6B aligned8/1000 @320 | 9.96 | 20.11 | — | 1.17 |
| 0.6B aligned5/1000 @320 | 11.55 | 18.98 | — | 1.20 |
| PTQ 8-bit @320 (n=100) | 2.05 | 4.36 | ~3.29 GB | 0.99 |
| **PTQ 8-bit @1000 (n=100)** | **1.77** | **3.62** | ~3.29 GB | 0.35 |
| PTQ 8-bit @2000 (n=50) | 1.17 | 3.41 | ~3.29 GB | 0.29 |
| fp16 @320 (n=50) | 1.48 | 4.66 | ~3.4 GB | — |
| fp16 @1000 (n=50) | 1.06 | 3.64 | ~3.4 GB | — |
| **PTQ 8-bit @1000, full clean** | **2.00** | — | ~3.29 GB | 0.35 |
| **PTQ 8-bit @1000, full other** | — | **4.14** | ~3.29 GB | 0.35 |

- 8-bit PTQ is **lossless vs fp16** at 320 ms (1.48/4.55 vs 1.48/4.66) and fast
  (cached dequantization). 1000 ms beats 320 ms on both splits; 2000 ms is worse
  than 1000 on `other`.
- Group-32 4-bit collapses (35.59/45.68, 171/124 loop truncations): the
  storage→WER frontier is a cliff — ternary 2.23 GB/15 WER, 8-bit 3.29 GB/~2
  WER, nothing viable between.
- Full-split `other` @1000 measured: **4.14 WER / 1.63 CER** (2 939 utts) — the
  R4 frontier point is 1.997 / 4.144 at 1000 ms, fp16-class on both splits.

## 2026-12-01 — R5–R9 opened (quantizer geometry, objective, coverage, edge)

R0–R4 are measured/closed. The consolidation's own conclusion — "what remains
is a different quantizer/architecture, not another allocation" — plus one
untested objective and the unstarted edge track define the next plan. Literature
review: PT2-LLM (asymmetric ternary + iterative fitting, arXiv 2510.03267),
InterSpeech 2025 ultra-low-bit PTQ (k-means grids + outlier retention),
VibeVoice-ASR-BitNet (ternary LM + INT8 encoder + ggml SIMD, RTF < 1 on CPU,
arXiv 2607.21075).

- **R5 (complete, both rejected):** quantizer geometry — R5a asymmetric ternary
  15.68/18.52 at step 1600 (clean worse, other better), R5b corrected iterative
  grid 24.68 clean. Both fail the both-splits rule; direction closed.
  [`docs/r5_quantizer_arms.md`](r5_quantizer_arms.md).
- **R6 (void):** prefix-state supervision — both the candidate (`17708`) and
  the control (`17802`) collapsed late (20-utt guardrail ≈2 270–2 298, CE ≈3.2);
  the rollout recipe itself is unstable at 1.7B, so the objective is untested.
  See [`docs/r6_r9_arms.md`](r6_r9_arms.md).
- **R7 (closed, all rejected):** coverage of the non-ternary 81.7% — R7a and
  the R7-E arms (emb8/emb6/encattn/encffn/encg128) all fail the +0.5 `other`
  bound (see `docs/r7_coverage_arms.md`). Retained 1.540 GB artifact stands.
- **R7a (rejected, frontier point recorded):** encoder INT8 PTQ + ternary
  decoder → **14.94 / 20.45** at **≈1.238 GB** (base 1.540 GB canonical).
  Clean −0.21, other +1.47 (outside the +0.5 bound). 19.6% smaller; not
  promoted. See
  [`docs/r6_r9_arms.md`](r6_r9_arms.md).
- **R6–R9:** full preregistration in [`docs/r6_r9_arms.md`](r6_r9_arms.md).
- **R6 (preregistered, not launched):** prefix-state supervision — distil on the
  student's *own generated prefixes* rather than teacher-forced positions (the
  one objective the state-distillation study leaves untested). Target: the
  +5.3 streaming-vs-offline gap.
- **R7 (preregistered, not launched):** quantization coverage — extend the
  policy to the audio encoder (ternary or INT8), the frontier axis below
  2.23 GB. VibeVoice uses I8_S for the encoder and I2_S for the LM.
- **R8 (preregistered, not launched):** Stage 5 edge runtime — packed-ternary
  CPU kernels (bitnet.cpp/ggml-style maddubs) and CPU RTF at 320 ms; this is
  where the "CPU/edge" claim is proven.
- **R9:** full-split confirmation + write-up for any winner.

## 2026-12-17 — R10 opened (data scale / new-domain pool)

- **R10-D1 (closed, rejected):** new-domain mixed pool (clean/train.360 +
  other/train.500, shuffled 6 000-utt slice of a 40 000-utt/137 h pool) with
  the identical b12 recipe. step1600 **16.95 / 22.05** (worse both); step2000
  **14.72 / 24.66** (+5.68 `other`) — split trade-off, reject. D2 not launched
  per stop rule. Prereg/results: [`docs/r10_data_scale.md`](r10_data_scale.md).

## 2026-12-21 — R19–R26 closed; frontier and next wave

Control b12 step1600: 15.148 / 18.977 (50 utt), 15.755 / 19.989 (100 utt),
exact-Q full-C 17.021 / 22.884. Two arms meet the both-splits-below rule at
50 and 100 utts (point estimates): **R21** clean-360 data step2000
(11.758/16.136; 100-utt 14.317/18.856; full 15.752/20.857) and **R22**
stochastic precision p=.15 step1600 (14.089/17.500; 100-utt 14.649/19.649;
full 13.582/21.136, full clean CI [−5.74,−1.45] excludes 0, loops 19/134 vs
203/358). Neither meets the strict R18 CI rule on both splits; gate
≤3.74/≤6.11 unmet; no promotion, retained control unchanged. R19/R20/R23/
R24/R25b/R26 rejected; R25a failed 100-utt confirmation (`other` +0.11).
Running: R27 (clean-360 + U1 unfreeze), R28 (half-LR continuation of R21),
R29 (half-LR continuation of R22). Details: `r19_r21_arms.md`,
`r22_r23_arms.md`, `r26_data_stoch.md`, `r27_data_unfreeze.md`,
`r28_continue.md`, `r29_continue_stoch.md`, `frontier_status_2026-12.md`.
