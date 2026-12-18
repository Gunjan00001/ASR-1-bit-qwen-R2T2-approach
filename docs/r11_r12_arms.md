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
