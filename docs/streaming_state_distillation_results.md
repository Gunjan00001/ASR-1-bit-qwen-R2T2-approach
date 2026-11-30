# Streaming-state distillation — results

**Status: IMPLEMENTED, TESTS GREEN, RUN PREREGISTERED (2026-12-01).**
No WER number yet; this file is updated only with measured values.

Design: [`streaming_state_distillation_design.md`](streaming_state_distillation_design.md).

## What was implemented

- `src/asr1bit/train/qat.py`
  - `LayerStateTap`: forward hook recording one decoder layer's hidden state.
  - `state_distillation_loss`: masked `MSE(LN(h_student), LN(h_teacher))` on
    positions with `labels != -100`; prompt/audio positions never contribute.
  - `state_distill_lambda`: linear warmup; `weight <= 0` returns exactly 0.0.
- `scripts/run_stage1_qat.py`
  - `--state-distill-weight` (default **0**), `--state-distill-layer` (default
    14), `--state-distill-warmup` (default 200).
  - Taps are created only when the weight is positive and the frozen teacher is
    present; the teacher forward already runs for the KL term.
  - The state term is added after the KL/QEC terms: `loss += λ(step) · L_state`.
  - History records `state` and `state_lambda`.
- `tests/test_state_distillation.py` — the seven design-doc properties plus the
  hook and warmup: temporal alignment, chunk mask, padding invariance, no
  future information, student-only gradients, frozen teacher, λ=0 exactness.
  **500 passed, 2 skipped; Ruff clean.**

## Pre-registered pair

- **A (control):** b12 recipe, 2 000 steps, from `b12/step1600`, 40-step
  fp-only delay, `lr 2.5e-6` cosine, frozen teacher KL 0.05.
- **B (treatment):** A + `--state-distill-weight 0.05 --state-distill-layer 14
  --state-distill-warmup 200`. Single variable: the state term.
- **Accept:** both 50-utt splits strictly below 15.148/18.977, loops not
  increased, stable training; 100-utt paired confirmation only if both improve.
- **Reject:** either split worse, loops increased, or instability. The abort
  guard remains `--abort-max-grad 1000 --abort-after 2`.

## Job ledger

| job | what | status |
|---|---|---|
| — | implementation + tests | complete (2026-12-01) |
| — | A/B pair | preregistered, not launched |
| — | 1200/1600/2000 sweep | pending the pair |
