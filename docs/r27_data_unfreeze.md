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

### R27 100-utt paired confirmation (step2000, 2026-12-22) — CONFIRMED

Control 100-utt 15.7546 / 19.9887; paired bootstrap 10 000, seed 0.

| split | R27 step2000 | Δ | 95% CI | loops |
|---|---:|---:|---|---:|
| clean | **13.322** | **−2.43** | **[−4.18, −0.69]** | 0 |
| other | **19.026** | −0.96 | [−3.03, +0.83] | 0 |

Both point estimates improve, loops 0/0, and the clean CI excludes zero:
under the R18 strict rule **R27 is the first arm confirmed at 100 utts**. It
also dominates R21/R22 at 100 utts on clean (R21 14.317, R22 14.649) with
`other` comparable (R21 18.856, R22 19.649). Full-split exact-Q confirmation
launched (`r27_full`, clean n=2620 / other n=2939) against
17.021 / 22.884. Gate ≤3.74/≤6.11 unchanged; confirmation is evidence, not a
gate pass.

### R27 full-split exact-Q confirmation (2026-12-22) — BOTH SPLITS SIGNIFICANT

Exact-Q semantics (`--materialize-effective 1`), 320 ms, official protocol;
control = full-C `base3_full_{clean,other}_c` (17.021 / 22.884); paired
bootstrap 10 000, seed 0.

| split | n | R27 step2000 | control C | Δ | paired 95% CI | loops (R27 vs ctrl) |
|---|---:|---:|---:|---:|---|---|
| clean | 2620 | **13.887** | 17.021 | **−3.13** | **[−5.38, −1.19]** | 63 vs 203 |
| other | 2939 | **19.890** | 22.884 | **−2.99** | **[−4.99, −1.42]** | 66 vs 358 |

Both full-split CIs exclude zero, both loop counts fall 3–5×, and this adds
to the strict 100-utt confirmation (clean CI excludes zero) and the 50-utt
both-splits pass. **R27 step2000 is promoted as the new line-best retained
research checkpoint** (tag `0.2.55`), replacing b12/step1600 as the project
frontier. The stage gate ≤3.74 / ≤6.11 is **unmet**, so `0.3.0` remains
untagged. Checkpoint: `data/checkpoints/qat_stream_r27_s2000/step2000.pt`
(SHA-256 `13fbfc53…9f0820`).
