# R27 — clean-360 data + U1 unfreeze combo (pre-registration, 2026-12-21)

**Context.** R21 (clean-360-only 6 000 pool) is the strongest 50-utt both-splits
arm: step2000 **11.758 / 16.136** (vs 15.1483 / 18.9773); 100-utt both point
estimates below (14.317 / 18.856), full splits both point estimates below
(15.752/20.857 vs 17.021/22.884; CIs include 0). R14-U1 (unfreeze
`embed_tokens,lm_head,norm`) was a clean-gain near miss: 13.877/19.205 at 50
(−1.27/+0.23), 100-utt 14.54/20.39 (−1.22/+0.40).

R26 (data + p=.15 stochastic) was rejected (other 23.75). R27 instead pairs
the data win with the mechanism whose `other` cost was smallest (+0.23),
hoping to keep both splits below control while further lowering clean.

**Arm.** Identical to R21 (clean-360 6 000 cache; aligned-n 6000, op-max 2400,
train-n 2400; 2 000 steps; rev7 base; teacher KL 0.05), plus
`--unfreeze-patterns "embed_tokens,lm_head,norm"` (U1). Launcher
`scripts/qat_stream_r27.pbs`.

**Acceptance.** 50-utt sweep states 1600/2000/1200 clean+other; both splits
strictly below 15.1483 / 18.9773, loops not increased (≤0/4), then 100-utt
paired confirmation vs 15.7546 / 19.9887. Reject if either split worse or
loops rise; gate ≤3.74/≤6.11 unchanged. One dose.

## Results (2026-12-21)

Control 15.1483 / 18.9773 (loops 0/4), official 50-utt, 320 ms, quantized.

| state | clean | ΔC | other | ΔO | loops c/o | verdict |
|---|---:|---:|---:|---:|---:|---|
| 1600 | 14.513 | −0.64 | 19.659 | +0.68 | 0 / 0 | fails both-splits |
| **2000** | **12.606** | **−2.54** | **16.477** | **−2.50** | **0 / 0** | **passes 50-utt both-splits → 100-utt confirmation** |

Step2000 passes the preregistered 50-utt rule vs control with loops 0/0, but it
does **not** beat the R21 clean-360 frontier (11.758 / 16.136); stacking U1
unfreeze does not improve on the R21 data result. 100-utt confirmation launched
(`eval_n100.pbs`, RUN_TAG=r27_s2000, STEP=2000, job `21938`).
