# R11–R12 — recovery methods untried so far (pre-registration, 2026-12-19)

**Why these.** Every measured arm so far changes the precision allocation, the
schedule, the data or the objective. Two quantizer-side recovery methods from
the low-bit ASR/LLM literature remain untested here:

1. **Outlier-channel protection** (structured mixed precision): keep the few
   output channels whose rows carry extreme magnitudes at full precision. Under
   a per-tensor ternary scale those rows dominate `gamma` and lose the most;
   removing them from the quantized grid is what "salient weight" / outlier
   retention methods (SpQR, OWQ, AWQ-style) rely on. Earlier mixed-precision
   arms here were *whole-layer* (k_proj fp16, co-training); per-output-channel
   structured protection was never measured.
2. **Stochastic precision** (InterSpeech 2025, *Towards One-bit ASR*): at each
   training step each layer is independently kept at full precision with
   probability ``p`` (a random precision schedule), rather than a fixed
   every-Nth-step global fp step (co-training, measured as a split trade-off)
   or stochastic *rounding* (measured harmful).

Control: `qat_stream_aligned17b12/step1600` — **15.1483 / 18.9773**, loops 0/4,
50-utt official protocol at 320 ms, A8 on. Every arm below is the identical b12
aligned recipe from `qat_17b_recover7/last.pt` (2 000 steps, lr 2.5e-6, 6 000
aligned, mix 0.5, `train-n 2400`, teacher KL 0.05, cadence unchanged) with one
new variable.

## R11 — outlier-row protection (`--outlier-frac 0.02`)

- Selection: for every BitLinear, the top **2 %** output rows by L2 norm of the
  shadow at init (`select_outlier_rows`, deterministic), stored in the
  checkpoint (`outlier_rows`) and restored at eval.
- Forward: protected rows are the full-precision shadow; the rest remain
  ternary `gamma*q`. No change to other layers, data or schedule.
- Storage: 2 % of 1.409 B decoder params at fp16 instead of 2-bit ⇒ about
  +28 M × (2 − 0.25) B ≈ **+49 MB**; report measured.
- Arms: one dose (2 %). A pass may be followed by a second preregistered dose
  only.

## R12 — stochastic precision (`--stochastic-precision 0.125`)

- After the b12 2 % delay, at each step every BitLinear is set to `alpha=0`
  (fp) independently with probability **0.125**; the rest run at the scheduled
  `alpha`. Expected fp budget equals the measured 12.5 % co-training arm, so
  any difference is attributable to per-layer stochasticity, not budget.
- Inference is unchanged (alpha=1, ternary).

## Staging, acceptance, stop rules

- **Pilot:** 100 steps, `ABORT_MAX_GRAD=1000`, then full 2 000-step runs.
- **Accept** only if **both** 50-utt splits are strictly below
  15.1483 / 18.9773 at some state (sweep 1200/1600/2000) with loops not
  increased (≤ 0/4), then 100-utt paired confirmation with the same sign.
- **Reject** if either split is worse or loops rise. Gate unchanged.
- Stop after one dose each; no frac/p sweeps unless a pass.

## Implementation (this pass)

- `src/asr1bit/bitlinear.py`: `outlier_rows` buffer; forward replaces those
  rows with the full-precision shadow.
- `src/asr1bit/train/outliers.py`: `select_outlier_rows`, `outlier_row_count`.
- `src/asr1bit/train/checkpoints.py`: saves/restores `outlier_rows` (legacy
  checkpoints without it still load).
- `src/asr1bit/train/qat.py`: `apply_stochastic_precision`.
- `scripts/run_stage1_qat.py`: `--outlier-frac`, `--stochastic-precision`.
- `scripts/eval_streaming.py`: `--outlier-frac` (fallback selection) and
  result fields `outlier_frac` / `outlier_rows`.
- Launcher: `scripts/qat_stream_mech.pbs` (`ARM=outlier|stochprecision`),
  resume-aware. Tests: `tests/test_r11_r12_mechanisms.py`.

## Results (2026-12-19) — R11 reject, R12 closest yet but fails the rule

Official 50-utt protocol; control 15.1483 / 18.9773 (CER 6.67 / 7.60; loops 0 / 4).

### R11 outlier-row protection (top 2% rows) — REJECT

| state | clean | ΔC | other | ΔO | loops c/o |
|---|---:|---:|---:|---:|---:|
| 1600 | 20.445 | +5.30 | 26.591 | +7.61 | 33 / 21 |
| 2000 | 21.186 | +6.04 | 46.932 | +27.95 | 83 / 23 |

Unstable training (loss 2.0 / max-grad 149 at step 1096) and a loop storm.
**Reject; no dose sweep.**

### R12 stochastic precision (p=0.125) — REJECT (not accepted)

| state | clean | ΔC | other | ΔO | loops c/o |
|---|---:|---:|---:|---:|---:|
| **1600** | **15.1483** | **0.00** | **18.068** | **−0.91** | 1 / 0 |
| 2000 | 22.034 | +6.89 | 17.500 | −1.48 | 4 / 0 |

Training verified (`stoch_fp_layers` mean 24.3 of 196 = 12.4 % per step, 401
records). Step-1600 clean is a **WER tie** with the control (different
hypotheses: 35/50 utterances differ; clean CER 6.92 vs 6.67 — worse; clean
loops 0→1; `other` CER 8.13 vs 7.60 — worse). Neither split is strictly below
the control, loops are not preserved, and CER is worse on both — **rejected
under the preregistered rule**. It is nevertheless the closest reading to date
on the pair (other WER −0.91 with no clean WER regression) and the only arm
whose `other` moved without breaking clean at step 1600; recorded as a signal,
no p sweep without a new preregistration.
