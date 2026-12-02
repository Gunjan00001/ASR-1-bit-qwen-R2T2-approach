# R5 — quantizer variants (pre-registration, 2026-12-01)

**Context.** The consolidation (`docs/research_consolidation_2026-12.md`) closed
every allocation, precision and objective arm measured so far and concluded the
remaining gap is a *different quantizer/architecture*. This is the first
preregistered arm of that kind. Literature basis:

- PT2-LLM, *Post-Training Ternarization* (arXiv 2510.03267): LLM weights are not
  always zero-mean; an asymmetric ternary grid (per-row offset `mu`) plus
  iterative ternary fitting (ITF) improves over symmetric absmax.
- Gu et al., InterSpeech 2025: distribution-aware (k-means-style) grids and
  mixed precision reach 2.12 bits at +0.17 WER on Whisper-large.

Neither idea is implemented in this repository: `quantize_ternary` is
symmetric with a one-shot `mean|W|` grid and has no offset term.

## Control and protocol (unchanged from b12)

| field | value |
|---|---|
| checkpoint | `data/checkpoints/qat_stream_aligned17b12/step1600.pt` |
| control WER | **15.1483 clean / 18.9773 other** (50-utt), 15.7546 / 19.9887 (100-utt) |
| gate | ≤3.74 clean / ≤6.11 other (unchanged, unmet) |
| recipe | b12: deep 9.85 base (`qat_17b_recover7`), lr 2.5e-6 cosine, 2 000 steps, 40-step delay, 6 000 aligned, mix 0.5, ternary `decoder_attn_ffn`, frog teacher KL 0.05 |
| evaluation | official prefix algorithm, 320 ms, greedy, 32 tokens/chunk, LSP margin 3 + loop truncation; fixed 50-utt clean/other; 100-utt paired confirmation if both improve |

## Arms

### R5a — asymmetric ternary (`--ternary-offset 1`)

Single variable: the dequantization gains a per-group offset,
`W ≈ gamma * q + mu` with `q = RoundClip((W - mu)/gamma)`, `mu` = group mean
(detached; derived, so no extra checkpoint state). Codes stay `{-1,0,+1}`.
Everything else is b12.

### R5b — iterative ternary grid (`--ternary-init iterative`)

Single variable: the starting scale is the least-squares ternary step found by
alternating assignment and update (`gamma = mean(|W| : |W| > gamma/2)`), instead
of one-shot `mean|W|`. Symmetric grid, codes and storage unchanged. Only the
initial/effective scale differs.

### Control (`ARM=control`)

Must reproduce the b12 pair on the same launcher; a control that drifts means a
confounded run and the arm is void.

## Staging and safety

1. Unit tests: `tests/test_ternary_offset.py` (13 tests: code alphabets,
   reconstruction error vs symmetric, group broadcast, BitLinear forward,
   CLI defaults).
2. **Pilot:** 100 steps, `ABORT_MAX_GRAD=1000`, no official WER. Abort criteria
   identical to the 4-bit pass: non-finite loss/grad, max grad > 1000 on two
   consecutive records, OOM, or loss > 10× control for 50 steps.
3. **Full run** only after the pilot log is clean. Checkpoints every 400 steps,
   save every 250, state sweep 1200/1600/2000 (state selection is load-bearing
   in this project).

Launcher: `scripts/qat_stream_r5.pbs` (`ARM=control|asym|iterative`,
`STEPS=`, `ABORT_MAX_GRAD=`).

## Acceptance

- **Accept for the arm** only if **both** 50-utt splits are strictly below
  15.1483 / 18.9773 with loops not increased and a 100-utt paired confirmation
  consistent in sign.
- **Reject** if either split is worse, loops rise, training is unstable, or the
  arm merely ties the control.
- The gate ≤3.74/≤6.11 is unchanged; an accepted arm that stays above the gate
  is a research checkpoint, not a promotion.
- Report packed size separately; `mu` costs one fp16/fp32 value per group
  (negligible), and packed-checkpoint support for the offset is **deferred**
  until the arm wins on WER.

## Stop rules

- One dose per arm: no sweep of `mu` granularity, no sweep of fitting
  iterations. If neither arm beats the control on both splits, close the
  "ternary grid geometry" direction and record the negative result.
- A single-split winner is recorded as such and is not promoted.

## Evidence

- Logs: `artifacts/stage3/qat_stream_r5_<arm>_s<steps>.log`
- Checkpoints: `data/checkpoints/qat_stream_r5_<arm>_s<steps>/`
- Results JSONs: `artifacts/stage1/` (trainer `--out`)
- Official eval: `scripts/eval_streaming.py` with the matching
  `--ternary-offset` / `--ternary-init` flags (the checkpoint does not carry
  the flag; the evaluator must be told, as with `--activation-quant`).

## Results (2026-12-02)

All values are the official 50-utt protocol, `quantized` condition only (the
`fp16` readout in the same JSONs is the documented invalid streaming baseline).

| arm | step | clean | other | loops c/o | vs control (15.15/18.98) |
|---|---:|---:|---:|---:|---|
| control (b12, retained) | 1600 | **15.15** | **18.98** | 0 / 4 | — |
| control replica (`r5_iterative`) | 1600 | 15.15 | 18.98 | 0 / 4 | exact reproduction |
| control replica (= b12 step 2000) | 2000 | **14.09** | 22.16 | 0 / 1 | clean −1.06, other **+3.18** |
| R5a asym | 1600 | 15.68 | 18.52 | 0 / 1 | clean +0.53, other −0.46 |
| R5a asym | 2000 | 16.74 | 26.82 | 3 / 3 | clean +1.59, other +7.84 |
| R5b corrected | 1600 | 24.68 | not evaluated | 0 / — | clean +9.53 (rejected on clean alone) |

**Verdicts (both-splits rule).**
- **R5a asymmetric ternary: REJECT.** It improves `other` (−0.46) but regresses
  `clean` (+0.53) at its best state and further at step 2000. No promotion.
- **R5b iterative grid (corrected): REJECT.** The scale refit after
  `--init-from` perturbs the trained grid; clean is +9.5 at step 1600.
- **Direction closed.** With both arms failing the pair rule, the preregistered
  stop rule closes "ternary grid geometry". Recorded as a negative result; no
  dose sweep.

**Incidental result — resolved, no promotion.** The control replica's
`step2000.pt` is **bit-identical** to the retained
`qat_stream_aligned17b12/step2000.pt` (392/392 tensors, max abs diff 0.0). Its
first official pair is **14.09 clean / 22.16 other**: clean improves −1.06 but
`other` regresses +3.18, so the retained step-1600 state (15.15 / 18.98) remains
the best both-splits operating point. The old figure caption that step 2000
"rises/collapses" is too strong for clean (0 loops, 14.09) but correct as a
promotion statement: the pair is worse. No 100-utt confirmation is warranted.
