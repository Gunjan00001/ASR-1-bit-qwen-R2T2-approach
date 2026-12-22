# R30 — R27 recipe with stronger frozen-teacher KL (w=0.1) (pre-registration, 2026-12-22)

**Context.** R27 (clean-360 data + U1 unfreeze) is the first strict-confirmed
arm at 100 utts: 13.322 / 19.026 vs control 15.7546 / 19.9887 (clean Δ −2.43,
CI [−4.18, −0.69]; other −0.96, CI [−3.03, +0.83]; loops 0/0), 50-utt
12.606 / 16.477, full-split exact-Q confirmation running. Every aligned
recipe to date uses frozen-teacher KL weight **0.05**; old stage-1 evidence
showed w=0.5 anchored distillation is destructive, but mild 0.1 was only a
handoff range suggestion and has never been tested in the aligned b12 recipe.

**Single variable.** `--distill-weight 0.1` (doubled from 0.05), everything
else identical to R27 (clean-360 6 000 cache, U1 unfreeze, 2 000 steps, lr
2.5e-6 cosine, teacher T=2). Hypothesis: a stronger fp16-teacher anchor
reduces quantization/domain regressions on `other` while retaining the R27
clean gain.

**Acceptance.** 50-utt states 1600/2000 clean+other; both strictly below
control 15.1483 / 18.9773, loops ≤0/4, then 100-utt paired confirmation vs
15.7546 / 19.9887. To advance beyond R27 it must also beat R27's confirmed
100-utt pair (13.322 / 19.026) in point estimate on both splits. Reject on
either split worse or loops up. Gate unchanged. One dose; launcher
`scripts/qat_stream_r30.pbs`.

## Results (2026-12-22) — REJECT (clean loops)

Control 15.1483 / 18.9773 (loops 0/4), official 50-utt, 320 ms.

| state | clean | ΔC | other | ΔO | loops c/o | verdict |
|---|---:|---:|---:|---:|---:|---|
| 1600 | 13.877 | −1.27 | 17.614 | −1.36 | **20** / 0 | reject (clean loops) |
| 2000 | **12.076** | **−3.07** | **17.045** | **−1.93** | **18** / 0 | reject (clean loops) |

Both splits improve in point estimate at both states, but clean loop truncations
rise from 0 to 18–20, violating the preregistered loops-not-increased rule.
Teacher KL 0.1 is rejected; the point WER gain is not usable with the loop
blow-up. One dose; direction closed.
