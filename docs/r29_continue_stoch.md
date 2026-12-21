# R29 — half-LR continuation of the R22 stochastic-precision winner (pre-registration, 2026-12-21)

**Rationale.** R22 (stochastic precision p=0.15, b12 recipe) passes the 50-utt
both-splits rule at step1600 (14.089 / 17.500 vs 15.1483 / 18.9773), keeps
both 100-utt point estimates below control (14.649 / 19.649 vs 15.7546 /
19.9887; CIs include 0), and its full-split `clean` improvement is significant
(−3.44, 95% CI [−5.74, −1.45]); full `other` is running. Like R21, its
step2000 was worse on `other` (19.091), so the best state is mid-schedule.
R28 tests whether half-LR continuation extends the clean-360 data winner; R29
tests the same extension for the stochastic-precision winner. From R22
step1600, fresh cosine at **halved LR 1.25e-6**, same b12 aligned recipe/data
(`qat_clean_train.100_n8000`), `--stochastic-precision 0.15`, 2 000 steps.

**Arm.** Launcher `scripts/qat_stream_r29.pbs` (`ARM=stochp015`,
`RUN_TAG=r29_s2000`, init R22 `step1600.pt`, lr 1.25e-6).

**Acceptance.** Must beat the R22 best pair (14.089 / 17.500 at 50 utt) on
both splits with loops not increased (≤0/4), then 100-utt paired confirmation.
Reject if either split worse vs that frontier. Gate unchanged. One dose; no LR
sweep.

## Results (2026-12-22) — REJECT

Official 50-utt (control 15.1483 / 18.9773; R22 frontier 14.089 / 17.500):

| state | clean | other | loops c/o | verdict |
|---|---:|---:|---:|---|
| 1600 | 17.267 | 24.545 | 0 / 0 | both worse |
| 2000 | 13.559 | 22.386 | 0 / 0 | other +4.89 → reject |

Half-LR continuation from R22 step1600 does not extend the stochastic-precision
winner; `other` degrades sharply (as in R28's clean-360 continuation). Close
the continuation direction for both frontier checkpoints.
