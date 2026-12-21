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
