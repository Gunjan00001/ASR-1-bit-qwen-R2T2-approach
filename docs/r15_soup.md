# R15 — checkpoint soups (pre-registration, 2026-12-19)

**Idea.** Fine-tuned checkpoints in the same basin often average to a better
model ("model soup"). All b12-line checkpoints share the same base
(`qat_17b_recover7`) and recipe, so their fp32 shadow tensors can be averaged
post hoc — no training. Averaging happens in shadow space *before* ternary
quantization (the evaluator quantizes the averaged shadows normally).

**Tool.** `scripts/soup_checkpoints.py` (weighted average of `shadows`;
`outlier_rows` kept only if identical; tested in `tests/test_soup.py`).
Each soup is saved as a normal checkpoint and evaluated with
`scripts/eval_streaming.py` (official 50-utt protocol, 320 ms, A8 on).

**Arms (both fixed before evaluation).**
- **S1 — same-run state soup:** `aligned17b12/step1600` 0.5 +
  `aligned17b12/step2000` 0.5 (15.15/18.98 + 14.09/22.16 individually).
- **S2 — independent fine-tune soup:** `aligned17b12/step1600` 0.5 +
  `r10_d1/step2000` 0.5 (15.15/18.98 + 14.72/24.66 individually; different
  training data, same base).

**Acceptance.** Both 50-utt splits strictly below the retained control
15.1483 / 18.9773 with loops not increased (≤ 0/4), then 100-utt paired
confirmation with the same sign. Reject if either split is worse. Gate
unchanged. No weight sweep beyond the two preregistered soups unless one wins.

**Measurement notes.** A soup is not a new training result; report the exact
source checkpoints, weights, and that evaluation uses the standard STE
(alpha=1) forward.

## Results (2026-12-19) — both soups REJECT

Official 50-utt protocol; control 15.1483 / 18.9773 (loops 0/4).

| soup | sources | clean | other | loops c/o | verdict |
|---|---|---:|---:|---:|---|
| **S1** same-run states | b12 step1600 + step2000 (0.5/0.5) | 16.314 | 21.932 | 0 / 3 | worse both → reject |
| **S2** cross-arm | b12 step1600 + r10_d1 step2000 (0.5/0.5) | 15.572 | 19.545 | 0 / 0 | worse both → reject |

Averaging shadow weights across states (S1) or across arms (S2) degrades both
splits: the checkpoint interpolation is not a valley here (the recipe's
late-state trade-off dominates; averaging b12's 15.15/18.98 with a
better-clean/worse-other state pulls `other` up). Soup direction closed.
