# Frontier status — R4–R8 (2026-12-03)

Consolidated record for the "least-WER / storage→WER frontier" line
(`docs/extensive_research_plan.md`, `docs/r5_quantizer_arms.md`,
`docs/r6_r9_arms.md`). All WER values are the official Qwen3-ASR prefix
algorithm at 320 ms, greedy, 32 tokens/chunk, LSP margin 3 + loop truncation,
`quantized` condition only, fixed 50-utt diagnostic subset (seed 0).

## Headline

The **retained operating point is unchanged**: ternary
`qat_stream_aligned17b12/step1600` at **15.15 clean / 18.98 other**
(**1.540 GB** canonical Base-3 artifact; the historical 2.232 GB figure
double-counted the tied embedding — see `docs/base3_compression_analysis.md`).
No R5–R7 arm is promoted. The two genuinely new measurements are a *free*
frontier point (PTQ-8 at 1000 ms, full splits) and a *smaller* hybrid whose
`other` split is outside bound.

## R4 — storage→WER frontier (complete)

| point | chunk | clean | other | n | size |
|---|---:|---:|---:|---:|---:|
| PTQ 8-bit, full splits | 1000 ms | **1.997** | **4.144** | 2 620 / 2 939 | ~3.29 GB |
| fp16 reference (50 utt) | 320 ms | 1.48 | 4.66 | 50 | ~3.4 GB |

PTQ-8 is fp16-class on both full splits. It is a packaging/serving result: at
3.29 GB it barely compresses versus fp16. The frontier between ternary (1.54 GB
→ 15 WER) and 8-bit (3.29 GB → 2 WER) remains a cliff: per-group 4-bit and
2.5-bit both collapse.

## R5 — quantizer geometry (complete, both rejected)

| arm | step | clean | other | verdict |
|---|---:|---:|---:|---|
| R5a asymmetric ternary | 1600 | 15.68 | 18.52 | reject (clean +0.53) |
| R5a asymmetric ternary | 2000 | 16.74 | 26.82 | reject |
| R5b iterative grid (corrected) | 1600 | 24.68 | — | reject (clean +9.53) |

The direction ("different ternary grid geometry") is closed by the
preregistered stop rule. Two engineering lessons are recorded: a grid-init flag
is a no-op until it is reapplied after `--init-from` (fixed with
`reinitialize_ternary_scales`), and an eval JSON contains both `fp16` and
`quantized` conditions — only `quantized` is valid.

## R6 — prefix-state supervision (void)

Candidate (state loss 0.05) and control (no state loss) both collapsed late:
CE ≈3.2 and 20-utt guardrail ≈2 270–2 298 WER by step 2000, after a healthy
step-1750 reading (CE ≈0.07). The failure is the **on-policy rollout recipe at
1.7B**, not the state term, so the objective remains untested. Do not launch
further rollout arms until the late collapse is diagnosed.

## R7a — encoder INT8 coverage (reject, frontier point)

| point | clean | other | size |
|---|---:|---:|---:|
| ternary decoder (control) | 15.15 | 18.98 | 1.540 GB |
| + encoder INT8 (144 proj) | **14.94** | 20.45 | **≈1.238 GB** |

Clean −0.21, other **+1.47** (bound was +0.5) → reject. The hybrid is **19.6%
smaller** (302 M encoder params at 1 byte vs 2: −302 MB) and is the first point
measured below the canonical 1.540 GB artifact. A calibration or
partial-coverage variant is a new preregistration, not a dose sweep.

## R8 — exact-Q semantics (reference measured, parity running)

The packed-path parity failure came from the STE expression `W + (Q − W)`, which
a packed checkpoint cannot reproduce. R8 adopts **exact fixed-code `Q`**
inference as the deployment semantics. The reference is measured:

| semantics | clean | other |
|---|---:|---:|
| STE forward (default) | 15.15 | 18.98 |
| **exact `Q` (deployment reference)** | **13.88** | **19.32** |

Clean improves −1.27, other +0.34; not a promotion, but the reference the packed
path must reproduce. **Packed parity passes exactly**: WER/CER Δ = 0.0 on both
splits (13.877/5.409 clean, 19.318/7.910 other). The packed representation is a
valid deployment reference; CPU RTF < 1 with a SIMD kernel remains the final
gate and is not claimed.

## What is actually left

1. Finish R8's exact-Q reference and decide the deployment semantics.
2. Any coverage work: calibration or partial encoder coverage (new prereg).
3. A stable on-policy base before the prefix-state objective can be tested.
4. R9: full-split confirmation for any winner (none yet) and figure
   regeneration; `main` stays at the Stage-0 gate.

## Addendum — 2026-12-16: CPU weight cache and activation-quant semantics

- **CPU inference cache.** Profiling the 0.6B ternary on CPU showed 81% of the
  time was re-quantizing all 196 decoder weights on every forward.
  `_effective_cached` (set by `materialize_effective_weights` and the packed
  loader) now uses the exact-Q matrix directly. Microbench same-process:
  23–47× per linear; end-to-end CPU RTF on 16 threads of the shared login node
  moved **14.58 → 1.57** (A8 on) / **→ 1.24** (A8 off diagnostic). Still not a
  clean `<1` claim: the login node was at load average ~375.
- **Activation-quant flag semantics.** `BitLinear` defaults A8 ON; the trainer
  defaults OFF; `eval_streaming.py` previously only ever applied ON (the `0`
  flag was a no-op and JSONs recorded `activation_quant: false` while A8 was
  actually on). The evaluator now honors both directions and defaults to **A8
  on** (protocol of record). A8 off measured on the retained b12/step1600:
  **16.21 clean / 20.34 other** (CER 7.81 / 8.42, loops 0/3) — worse than A8 on
  (15.15 / 18.98), so the retained operating point stands and A8 on is kept.

### CPU RTF — where it stands (2026-12-16)

| config (0.6B ternary, 320 ms, aligned8/step1000) | RTF |
|---|---:|
| fp32 path before cache (16 threads) | 14.58 |
| cache + A8 on, 4 threads | 2.61 |
| cache + A8 on, 8 threads | 1.81 |
| **cache + A8 on, 16 threads** | **1.40** |
| cache + A8 on, 32 threads (oversubscribed node) | 10.28 |
| cache + A8 off (diagnostic), 16 threads | 1.24 |

All on the shared JIIT login node at load average ≈350–375 on 32 cores, so
these are contention-dependent and **not** a speed claim. What is established:
the 10× cache win is structural (microbench 23–47× per linear, same process),
and RTF is now ≈1.4 despite the node being oversubscribed 10×. A clean `<1`
claim needs a quiet-machine benchmark and/or a decode kernel for the M=1 GEMV
(`_int_mm` is 2.6–4.2× faster for M≥16 but slower at M=1;
`_weight_int8pack_mm` is 0.01–0.18× here).


## Addendum — 2026-12-17: R7 coverage arms (embeddings + encoder) all rejected

Prereg `docs/r7_coverage_arms.md`. Control 15.1483 / 18.9773; bound +0.5 both splits.

| arm | clean | other | artifact | verdict |
|---|---:|---:|---:|---|
| emb8 (tied embedding/LM head INT8) | 15.25 | 20.11 (+1.14) | 1.229 GB | reject |
| emb6 (INT6) | 15.04 | 19.55 (+0.57) | 1.151 GB | reject |
| encattn (encoder attention only INT8) | 15.25 | 19.66 (+0.68) | 1.439 GB | reject |
| encg128 (full encoder per-group 128) | 14.62 | 20.23 (+1.25) | 1.238 GB | reject |
| encffn (encoder FFN only INT8) | 14.73 | 19.77 (+0.80) | 1.338 GB | reject |

No coverage extension passes the +0.5 `other` bound; the best clean result
(−0.53) still loses `other`. All five arms reject; E6 combination not launched
by the stop rule. The retained operating point is unchanged.


## Addendum — 2026-12-19: R10 data-scale arm (new-domain pool) rejected

Prereg `docs/r10_data_scale.md`; control 15.1483 / 18.9773.

| state | clean | other | loops c/o | verdict |
|---|---:|---:|---:|---|
| step 1600 | 16.95 (+1.80) | 22.05 (+3.07) | 0 / 0 | worse both |
| step 2000 | 14.72 (−0.42) | 24.66 (+5.68) | 0 / 4 | split trade-off → reject |

New speakers/domains (clean-360 + other-500) shift the same clean-vs-other
trade-off seen at late states and do not improve the pair. R10 closed; no D2.

## Addendum — 2026-12-19: mechanism arms R11–R18

Control 15.1483 / 18.9773 (50 utt); 100-utt control 15.7546 / 19.9887.
Preregs: `r11_r12_arms.md`, `r13_prefix_state.md`, `r14_hp_tuning.md`,
`r15_soup.md`, `r16_stochastic_precision_doses.md`, `r17_unfreeze_stoch.md`,
`r18_confirmation.md`.

### 50-utt sweeps (best state, step 1600 unless noted)

| arm | clean | ΔC | other | ΔO | loops | verdict |
|---|---:|---:|---:|---:|---:|---|
| R11 outlier-row protection | 20.445 | +5.30 | 26.591 | +7.61 | 33/21 | reject (unstable) |
| R12 stochastic precision p=.125 | 15.148 | 0.00 | **18.068** | **−0.91** | 1/0 | reject (clean tie, loops) |
| R13 prefix-state (mix .1) | **13.983** | **−1.17** | 19.432 | +0.45 | 1/4 | reject (other +) |
| R14-U1 unfreeze embed/norm | **13.877** | **−1.27** | 19.205 | +0.23 | 0/4 | reject (other +) |
| R16a p=.0625 | 16.949 | +1.80 | 20.455 | +1.48 | 0/0 | reject |
| R16b p=.25 | **13.771** | **−1.38** | 21.705 | +2.73 | 0/0 | reject (other) |
| R17 unfreeze + stoch p=.125 | 20.021 | +4.87 | **17.159** | **−1.82** | 11/0 | reject (combo unstable) |
| R15 soup S1 (b12 1600+2000) | 16.314 | +1.17 | 21.932 | +2.95 | 0/3 | reject |
| R15 soup S2 (b12 1600 + r10d1 2000) | 15.572 | +0.42 | 19.545 | +0.57 | 0/0 | reject |

### 100-utt paired confirmation (R18, paired bootstrap 10 000, seed 0)

| arm | clean | ΔC [95% CI] | other | ΔO [95% CI] | outcome |
|---|---:|---|---:|---|---|
| R16b p=.25 | **13.32** | **−2.43 [−4.67, −0.17]** | 22.71 | +2.72 [−1.00, +6.84] | clean confirmed; fails pair |
| R13 prefix-state | **13.82** | **−1.93 [−3.42, −0.52]** | 20.50 | +0.51 [−1.10, +2.30] | clean confirmed; fails pair |
| R14-U1 unfreeze | 14.54 | −1.22 [−2.54, +0.00] | 20.39 | +0.40 [−0.80, +1.72] | borderline clean; fails pair |
| R12 p=.125 | 24.10 | +8.35 [−2.70, +29.24] | 20.16 | +0.17 [−2.83, +3.35] | 50-utt gain did not replicate |

**Conclusion of R11–R18.** No arm is confirmed; no promotion. Two mechanisms
give statistically robust **clean** improvements at 100 utts (stochastic
precision p=.25: −2.43; prefix-state: −1.93), and the clean best of any arm is
now **13.32** — but every clean-gain arm pays on `other` (+0.4 to +2.7). R12's
`other` gain existed only at 50 utts. The combo R17 destabilises clean. Gate
≤3.74/≤6.11 unchanged. Next wave R19–R21 targets the trade-off (annealed
stochastic precision, prefix+unfreeze, clean-360-only new-domain data).

## Addendum — 2026-12-21: R19–R26 closed; R21/R22 frontier candidates

Control b12 step1600: 15.1483 / 18.9773 (50 utt), 15.7546 / 19.9887 (100 utt),
full-C 17.021 / 22.884 (exact-Q, n=2620/2939).

| arm | 50 utt clean/other | 100 utt clean/other | full clean/other | verdict |
|---|---|---|---|---|
| **R21** clean-360 data step2000 | **11.758 / 16.136** | 14.317 / 18.856 (CIs include 0) | 15.752 / 20.857 (CIs include 0; loops 93/112) | candidate, no promotion |
| **R22** stoch p=.15 step1600 | **14.089 / 17.500** | 14.649 / 19.649 (CIs include 0) | 13.582 / 21.136 (clean CI excludes 0; other CI includes 0; loops 19/134) | candidate, no promotion |
| R25a resampled 6k step2000 | 12.394 / 18.409 | 14.373 / **20.102** | — | not confirmed |
| R25b wide pool 12k step2000 | 13.983 / 18.295 | **24.931** / 19.196 | — | reject (73 loops) |
| R26 data + p=.15 | 12.606 / 23.750 | — | — | reject |
| R27–R29 | data+U1, half-LR continuations from R21/R22 | — | — | running |

R21/R22 are the only arms meeting both-splits-below at 50 and 100 utts (point
estimates). R22 additionally has a significant full-clean gain and much lower
loop counts on both full splits; neither meets the strict R18 CI rule on both
splits and the gate ≤3.74/≤6.11 is unmet, so the retained control is unchanged.

## Promotion — 2026-12-22: R27 step2000 is the new retained line-best

R27 (clean-360 6 000-utterance data cache + U1 unfreeze
`embed_tokens,lm_head,norm`, 2 000 steps from `qat_17b_recover7/last.pt`,
teacher KL 0.05) is the first arm to pass every confirmation bar:

| evaluation | control | R27 step2000 | Δ | 95% CI | loops |
|---|---:|---:|---:|---|---|
| 50 utt clean (STE) | 15.1483 | **12.606** | −2.54 | [−5.63, +0.52] | 0 vs 0 |
| 50 utt other (STE) | 18.9773 | **16.477** | −2.50 | [−6.15, +0.65] | 0 vs 4 |
| 100 utt clean | 15.7546 | **13.322** | **−2.43** | **[−4.18, −0.69]** | 0 vs 0 |
| 100 utt other | 19.9887 | **19.026** | −0.96 | [−3.03, +0.83] | 0 vs 0 |
| full clean (exact-Q) | 17.0211 | **13.887** | **−3.13** | **[−5.38, −1.19]** | 63 vs 203 |
| full other (exact-Q) | 22.8837 | **19.890** | **−2.99** | **[−4.99, −1.42]** | 66 vs 358 |

Promoted as the line-best retained research checkpoint (tag `0.2.55`),
superseding `b12/step1600`. The fixed gate ≤3.74 clean / ≤6.11 other is still
unmet, so `0.3.0` remains untagged; R30 (teacher KL 0.1) and R31 (3 000-step
schedule) are running as follow-ups on this recipe.
