# R6–R9 — preregistration (2026-12-01)

Continuation of [`docs/extensive_research_plan.md`](extensive_research_plan.md).
R5 is preregistered separately in [`docs/r5_quantizer_arms.md`](r5_quantizer_arms.md).
Everything below is **not launched** until its predecessor reports.

Common protocol: control `qat_stream_aligned17b12/step1600` (15.1483 / 18.9773,
50 utt; 15.7546 / 19.9887, 100 utt), official prefix algorithm at 320 ms, fixed
IDs from `docs/eval_utterance_ids.json`, both-splits acceptance, 100-utt paired
confirmation, loops may not increase. The gate ≤3.74/≤6.11 stays unchanged.

## R6 — prefix-state supervision (the untested objective)

**Hypothesis.** The streaming-vs-offline gap (+5.3) comes from the student's
*own* drifted prefixes, which teacher-forced gold targets never show. Training
on the states the model actually visits (DAgger-style) with the frozen teacher
as a per-state reference should reduce it. The state-distillation study matched
hidden states at teacher-forced target positions; this arm matches at
**student-generated prefixes**.

**Single variable.** Control = the existing on-policy CE path
(`--op-rollout`, train the reference remainder of the student's own prefixes).
Candidate = the same path **plus** a per-chunk term from the frozen teacher at
the student's prefix states (logit KL, or masked hidden-state MSE with
`--state-distill-*`), weight pre-registered at one value (λ=0.05, the
state-distill best dose) and one layer (20).

**Implementation — already in the tree.** On-policy rollout examples are
built by replaying the official algorithm on the *student's own* prefixes
(`src/asr1bit/train/onpolicy.py`), and are emitted with `"streaming": True`, so
`collate` sets `state_mask` and the existing masked state loss
(`src/asr1bit/train/state_distill.py`) applies exactly at those prefixes. R6 is
therefore a launcher configuration, not new code:

- control: `--op-rollout 1` (student rollout, `--op-distill 0`),
  `--state-distill-weight 0`
- candidate: same, plus `--state-distill-weight 0.05` (layer 20 default,
  LayerNorm on) with `--frozen-teacher 1 --distill-weight 0.05`

The confound to state explicitly: R6 changes the *supervision input* (aligned
targets → student rollout) relative to b12, so the control must be the rollout
recipe itself, not b12. Both arms share the same rollout, data and budget; the
only difference is the state term.

**Cost.** 1.7B, 2 000 steps, same launcher class as R5. ~12 h walltime.

**Accept.** Both splits below the control with loops not increased; 100-utt
confirmation of the same sign. **Reject** if either split is worse. This is the
last objective lever the project has not measured.

## R7 — quantization coverage (frontier axis below 2.23 GB)

**Hypothesis.** Only 60% of parameters (196 decoder projections) are quantized;
the audio encoder and everything else stay bf16, which is why packed size is
2.23 GB at 7.60 effective bits/param. VibeVoice-ASR-BitNet shows the encoder can
take INT8 (I8_S) and the LM ternary (I2_S) with modest accuracy loss. Extending
coverage is the frontier axis never tested here.

**Arms (one variable each).**
- **R7a — encoder INT8 PTQ** (no training): per-channel weight INT8 on the
  audio encoder through the existing `PTQLinear` path; measure size and WER.
- **R7b — encoder ternary QAT** (training): add an `encoder_attn_ffn` policy;
  same b12 recipe on the retained checkpoint.
- Embeddings/LM head stay high precision (ternary there is catastrophic in the
  published ablations).

**Accept.** Both splits within **+0.5 absolute** of the control with packed
size reduced by **≥15%**; loops not increased. **Reject** otherwise. Report
effective bits/param and measured bytes, never a formula-only estimate.

## R8 — Stage 5 edge runtime (CPU RTF < 1)

**Hypothesis.** A packed-ternary 0.6B with ggml/bitnet.cpp-style kernels
(`maddubs`-equivalent, 2-bit slots or base-3) reaches RTF < 1 at 320 ms chunks
with the LSP emission policy, making the "CPU/edge" claim measurable.

**Blocker to resolve first.** The 2026-10-26 packed-parity failure: the STE
forward (`W + (Q - W)`) is not reproducible from packed codes. R8 must choose
**exact fixed-code `Q` semantics** and re-baseline the control under it before
claiming parity.

**Arms.** (a) exact-`Q` torch reference WER; (b) packed-torch parity (identical
outputs); (c) SIMD/ggml kernel RTF on 1/2/4/8 threads.

**Accept.** (b) exact output parity on the 50-utt pair; (c) RTF < 1 in at least
one CPU configuration at 320 ms. Report threads, memory and chunk latency
separately. No speed claim without the parity gate.

## R9 — full-split confirmation and write-up

Full clean/other at 320 ms for any R5–R8 winner (≈110 GPU-h/split at the
measured RTF), paired bootstrap CIs, figures regenerated from artifacts, and a
single consolidated report. Promotion requires both-splits improvement with CIs
excluding zero. `main` advances only if a stage gate passes (rules.md R4).

## Sequencing

1. R5 (launched) → report either way.
2. R6 can run in parallel with R5 evaluation (different jobs, same recipe).
3. R7 after R5/R6, because it reuses whichever checkpoint is best.
4. R8 is independent of accuracy results and can start whenever a CPU box is
   available.
5. R9 only after at least one arm wins on both splits.

## R6 results (2026-12-03) — void, rollout recipe failed

| arm | CE @2000 | 20-utt stream WER | state loss |
|---|---:|---:|---:|
| candidate (state loss 0.05) | 3.16 | 2298.4 | 1.10 |
| control (no state loss) | 3.17 | 2272.2 | — |

Both arms diverged late (healthy at step ~1750, CE ≈0.07; collapsed by step
2000) with loop storms. The control is the rollout recipe itself, so the
failure is **not attributable to the state term**: on-policy rollout
supervision at the 1.7B from the deep 9.85 base is unstable in this budget.
The candidate's final eval was stopped once the collapse was unambiguous; no
full-sample promotion path is justified.

**Verdict: R6 is void, not negative.** The prefix-state objective remains
untested. Testing it requires a stable on-policy base first (e.g. apply the
state term to aligned-recipe batches while sampling the student's own prefixes),
which is a design change, not another dose. Stop rule: do not launch further
rollout arms at 1.7B until the late-step collapse is diagnosed.

## R7a results (2026-12-03) — reject (other outside bound)

Encoder INT8 PTQ (144 attention/FFN projections, per-channel) on the retained
ternary decoder, training-free, 50-utt official protocol:

| point | clean | other | loops c/o | packed size |
|---|---:|---:|---:|---:|
| control (b12 step1600) | 15.15 | 18.98 | 0 / 4 | 1.540 GB |
| **encoder-INT8 hybrid** | **14.94** | **20.45** | 0 / 3 | **≈1.238 GB** |

Clean improves −0.21; `other` regresses **+1.47**, outside the preregistered
+0.5 bound. **Reject as a promotion**, but record the frontier point: the
hybrid is **19.6% smaller** (302 M encoder parameters at 1 byte vs 2: 604 MB →
302 MB). Sizes use the canonical Base-3 artifact (1,539,710,262 B) as the base;
the pre-2026-11 2.232 GB figure double-counted the tied embedding
(`docs/base3_compression_analysis.md`). Size was computed from the safetensors
shapes (codes + per-channel fp16 scales); it is a serialization estimate, not a
measured packed file.

Next options if the coverage axis is revisited (not launched): encoder INT8 with
activation calibration, partial coverage (e.g. attention only), or R7b encoder
ternary QAT. Each is a new preregistration.

## R8 step 1 results (2026-12-03) — exact-Q reference

Exact fixed-code `Q` inference (`--materialize-effective`, 196 BitLinear
modules), 50-utt official protocol:

| semantics | clean | other | loops c/o |
|---|---:|---:|---:|
| STE forward (`W + (Q−W)`, default) | 15.15 | 18.98 | 0 / 4 |
| **exact fixed-code `Q`** | **13.88** | **19.32** | 0 / 4 |

Adopting exact `Q` as the deployment semantics moves clean −1.27 and other
+0.34. It is not a promotion (other is worse), but it is the reference a
packed/SIMD kernel must reproduce; the 2026-10-26 parity failure was measured
against the STE forward and is now reinterpreted rather than a defect.

## R8 step 2 results (2026-12-03) — packed parity PASSES

The canonical base-3 packed checkpoint (`base3_b12_step1600_canonical.a3p`)
evaluated on the same 50-utt protocol reproduces the exact-Q reference exactly:

| split | exact-Q WER/CER | packed WER/CER | ΔWER | ΔCER |
|---|---:|---:|---:|---:|
| clean | 13.877 / 5.409 | 13.877 / 5.409 | **0.0** | **0.0** |
| other | 19.318 / 7.910 | 19.318 / 7.910 | **0.0** | **0.0** |

196 ternary layers, 511 non-ternary entries. The 2026-10-26 parity failure is
resolved by the semantics choice: the packed path reproduces exact `Q`, not the
STE forward. **The packed representation is a valid deployment reference.**

Remaining R8 gate: **CPU RTF < 1**. The current packed torch path is a
correctness/parity implementation, not a SIMD kernel; no speed claim is made.
The preregistered acceptance requires an actual maddubs-style kernel at
320 ms — new engineering, not another evaluation.
