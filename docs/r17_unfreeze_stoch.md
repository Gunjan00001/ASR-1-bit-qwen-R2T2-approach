# R17 — combination: unfreeze high-precision parts + stochastic precision (pre-registration, 2026-12-19)

**Rationale.** Two independently tested single-variable arms improved opposite
halves of the pair:

- **R14-U1** (unfreeze `embed_tokens,lm_head,norm`): step1600 **13.877 clean
  (−1.27)** / 19.205 other (+0.23), loops 0/4.
- **R12** (stochastic precision p=0.125): step1600 15.1483 clean (tie) /
  **18.068 other (−0.91)**, loops 1/0.

Both are training-only (no change to the deployed ternary model, precision,
parameters or storage). If the two mechanisms are complementary, their
combination can land below the control on both splits.

**Single new arm (R17)** — the b12 aligned recipe with
`--unfreeze-patterns "embed_tokens,lm_head,norm" --stochastic-precision 0.125`
(launcher `ARM=unfreeze_stoch`). Compared against:
- the retained control 15.1483 / 18.9773 (loops 0/4),
- R14-U1 (13.877 / 19.205) and R12 (15.148 / 18.068) — the two parents.

**Accept** (both-splits rule): any state (1600/2000/1200) with both 50-utt
splits strictly below 15.1483 / 18.9773 and loops not increased (≤0/4), then
100-utt paired confirmation; reject otherwise. Gate ≤3.74/≤6.11 unchanged.

**Note.** A combination is a new preregistered arm (single variable = the
combination, parents already measured); it does not by itself promote either
parent. Pilot: 100 steps, `ABORT_MAX_GRAD=1000`, then full 2 000 steps.

## Results (2026-12-19) — REJECT (destabilised)

| state | clean | ΔC | other | ΔO | loops c/o |
|---|---:|---:|---:|---:|---:|
| 1600 | 20.021 | +4.87 | **17.159** | **−1.82** | 11 / 0 |
| 2000 | not evaluated (guardrail at 2000 collapsed to 150.1; job stopped after 1600) |

The stack does **not** combine: clean collapses (+4.87, 11 loops) even though
other improves −1.82. Training-time interaction (unfreezing + stochastic
precision) destabilises the run; reject. The clean-gain arms (R14, R13) and the
other-gain arm (R12) remain separate near-misses (see R18 confirmation).
