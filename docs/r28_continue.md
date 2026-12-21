# R28 — continuation of the R21 clean-360 winner at half LR (pre-registration, 2026-12-21)

**Rationale.** R21 clean-360 step2000 improved over step1600 on both splits
(12.500/16.477 → 11.758/16.136; 50 utt), and the 100-utt step2000 point
estimates both improved (14.317 / 18.856 vs 15.755 / 19.989). The old
clean-100 recipe's aligned axis saturated, but the new-domain pool may still be
descending at step 2000. This is a second fresh cosine phase from R21
`step2000.pt` at **halved LR 1.25e-6** (prior lesson: halving LR rescues deep
bases; fresh high LR can destabilise), same clean-360 cache, counts, steps
(2 000), teacher/mix/cadence.

**Arm.** `--init-from data/checkpoints/qat_stream_r10b/step2000.pt --lr 1.25e-6`
(all else b12/R21). Launcher `scripts/qat_stream_r28.pbs`.

**Acceptance.** To matter it must beat the current best pair (R21 step2000:
11.758 / 16.136 at 50 utt; 100-utt both 14.317/18.856) on both 50-utt splits
with loops not increased (≤0/4), then 100-utt paired confirmation. Reject if
either split worse vs that frontier. Gate unchanged. One dose; no LR sweep.

## Results (2026-12-21) — REJECT

Control 15.1483 / 18.9773 (loops 0/4).

| state | clean | ΔC | other | ΔO | loops c/o | verdict |
|---|---:|---:|---:|---:|---:|---|
| 1600 | 16.631 | +1.48 | 26.591 | +7.61 | 21 / 16 | blow-up → reject |
| 2000 | 15.784 | +0.64 | 63.864 | +44.89 | 21 / 31 | blow-up → reject |

Fresh high-phase continuation from R21 step2000 at half LR destabilises both
splits with heavy loop truncation (R21 itself was 0/0 loops at 50 utt). The
clean-360 step2000 state is a local optimum; do not continue it with a new
cosine phase. Reject, close direction. (R29 tests the same idea from R22; its
in-loop guardrail also shows late blow-up.)
