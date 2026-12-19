# R13 — prefix-state supervision on the stable aligned base (pre-registration, 2026-12-19)

**What is untested.** R6 (prefix-state supervision) was **void**: its rollout
recipe collapsed late (both arms, guardrail ≈2 280), so the objective — the one
untested objective in the project — has never been measured on a stable base.
R13 tests it on the **aligned recipe** and the measured state-distillation F
recipe.

**Why F as the base.** The state-distillation matrix
(`docs/streaming_state_distillation_results.md`) supervised hidden states at
teacher-forced target positions on the aligned recipe: arm F (λ=0.05, layer 20,
LayerNorm on) read **14.619 / 18.182** at 50 utt but only **14.981 / 20.045**
at the 100-utt confirmation → NO-GO (clean-only gain). What it never did is
supervise the states the *student itself visits* when streaming: the student's
own prefixes.

**R13 candidate.** The state-distill F recipe (aligned targets + masked
hidden-state MSE at layer 20, λ=0.05, LayerNorm; frozen teacher) with **one
new variable**: a share of the aligned op pool is replaced by **student-prefix
examples** — an on-policy rollout with the current student (`collect_op_examples`,
student mode) at `--prefix-rollout-n 300`, then
`mix_prefix_examples(op_pool, rollout_examples, mix_frac=0.1)`: 10 % of the
2 400-example pool (≈240 examples) become student-visited prefix states; the
other 90 % stay aligned. The existing masked state loss and CE then apply to
those states too (they carry `streaming: True`). No other recipe, data, lr,
schedule or cadence change.

**Why mixing should not destabilise.** R6 collapsed because the *entire*
training pool became rollout examples (rollout SFT, mix 0.5 with standard).
Here ≥90 % of the op pool is the stable aligned recipe and standard samples
remain; the expectation is the student-prefix share fixes the domain gap
without the runaway drift.

**Control numbers** (official 50 utt; 100 utt).

| point | clean | other | loops c/o |
|---|---:|---:|---:|
| b12 retained (step1600) | 15.1483 | 18.9773 | 0 / 4 |
| b12 100 utt | 15.7546 | 19.9887 | |
| state-distill F (step1600) | 14.619 | 18.182 | 0 / 5 |
| F 100 utt | 14.981 | 20.045 | 28 loops on other |

**Accept** (both-splits rule, against the retained b12 control): a state with
**clean and other both strictly below 15.1483 / 18.9773**, loops not increased
(≤ 0 / 4), then a **100-utt paired confirmation** requiring both splits below
15.7546 / 19.9887 with the same sign vs F. **Reject** on either split worse or
loops increased. Gate ≤3.74/≤6.11 unchanged.

**Stop rule.** One dose (mix 0.1, rollout 300). If it fails, close the objective
axis with a measured result; no mix-fraction sweep unless it passes.

**Cost.** Pilot: 100 steps, rollout 100 utts, `ABORT_MAX_GRAD=1000`. Full:
2 000 steps, rollout 300 (~1–2 h CPU/GPU rollout) + ~4 h QAT. Launcher
`scripts/qat_stream_r13.pbs`. Code: `mix_prefix_examples`
(`asr1bit/train/samples.py`), trainer flags `--prefix-rollout-n`,
`--prefix-mix-frac` (10 tests, suite 561).

## Results (2026-12-19) — REJECT (near-miss)

Official 50-utt; control 15.1483 / 18.9773 (loops 0/4); F parent 14.619 / 18.182.

| state | clean | ΔC | other | ΔO | loops c/o | verdict |
|---|---:|---:|---:|---:|---:|---|
| **1600** | **13.983** | **−1.17** | 19.432 | **+0.45** | 1 / 4 | clean gain; other above control → reject |
| 2000 | 16.949 | +1.80 | 21.932 | +2.95 | 1 / 9 | worse |

The prefix-state mix clearly helps `clean` (13.98 vs control 15.15) but `other`
is +0.45 vs control (still ≤ F's 18.18 at 50 utt but above control) and clean
loops rose 0→1. Fails the both-splits rule → **reject** (not promoted).
Recorded as a near-miss alongside R14 (13.877/19.205); both feed R17.
