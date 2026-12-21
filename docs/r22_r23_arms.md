# R22–R23 — interpolation follow-ups (pre-registration, 2026-12-20)

**Signals (50 utt; control 15.1483 / 18.9773; 100-utt control 15.7546 / 19.9887).**
- Stochastic precision: p=0.125 (R12) 15.1483 / **18.068** (clean tie, other
  −0.91); p=0.25 (R16b) **13.771** / 21.705 (clean −1.38, other +2.73).
  The dose curve crosses the control on both axes between 0.125 and 0.25.
- Prefix-state: F (no mix) 14.619 / 18.182; mix 0.1 (R13) **13.983** / 19.432
  (clean confirmed at 100: 13.82; other +0.51). R13 trades clean for other.

## R22 — stochastic precision p=0.15 (`ARM=stochp015`)

Midpoint between the two measured doses (0.125 and 0.25) to test the
pre-registered expectation that a p just above 0.125 keeps other below control
while making clean strictly below. Single variable: p=0.15; b12 aligned recipe,
2 000 steps, same lr/data/teacher.

## R23 — prefix-state mix 0.05 (R13 launcher, `MIX_FRAC=0.05`)

Half the R13 prefix share (of 2 400 examples: 120 student-prefix instead of
240), keeping rollout 300 and state-distill F recipe. Tests whether the other
penalty (+0.45 at 50 / +0.51 at 100) halves while retaining part of the clean
gain.

## Common rule
50-utt sweep states 1600/2000/1200 clean+other; **accept only if both splits
strictly below 15.1483 / 18.9773**, loops not increased (≤0/4), then 100-utt
paired confirmation vs 15.7546 / 19.9887. Reject if either split worse or loops
rise. Gate ≤3.74/≤6.11 unchanged. One dose each; no further sweep without a
pass.

## R24 — LoRA adapters on the ternary backbone (pre-registration, 2026-12-20)

**Untried.** The repo never implemented LoRA (old torchao incompatibility, then
the path was dropped). QLoRA-style practice keeps the low-bit backbone and adds
a small fp16 low-rank branch per projection. Added here as an optional
`lora_rank` on every `BitLinear`: `y = W_ternary x + (alpha/r) x A B` with
`lora_a` kaiming and `lora_b = 0` so the model starts exactly at the base.

**Arm R24 (`ARM=lora8`).** b12 aligned recipe from `qat_17b_recover7/last.pt`
(identical data/steps/lr/teacher to the control) with `--lora-rank 8` on all
196 decoder projections. The base shadow weights + scales remain trainable
(the standard `freeze_non_bitlinear` now also unfreezes `lora_a/lora_b`);
LoRA adds ~? M params (report exact once built). Checkpoints include the LoRA
parameters; evaluation uses the same `--lora-rank 8` (evaluator flag added).

**Acceptance.** Same both-splits rule: both 50-utt splits strictly below
15.1483 / 18.9773, loops not increased (≤0/4), then 100-utt paired confirmation
vs 15.7546 / 19.9887. Reject if either split worse. Gate unchanged. Note: a
LoRA model's deployed form is ternary backbone + tiny fp16 adapters; report
parameter/byte cost explicitly.

## Results (2026-12-20)

Control 15.1483 / 18.9773 (loops 0/4); 100-utt control 15.7546 / 19.9887.

### R22 p=0.15 — PASSES the 50-utt both-splits rule at step 1600

| state | clean | ΔC | other | ΔO | loops c/o | verdict |
|---|---:|---:|---:|---:|---:|---|
| **1600** | **14.089** | **−1.06** | **17.500** | **−1.48** | 0 / 0 | **passes → 100-utt confirmation launched** |
| 2000 | 13.771 | −1.38 | 19.091 | +0.11 | 0 / 0 | clean better, other worse |

At p=0.15 the two splits improve together, unlike p=0.125 (clean tie) and
p=0.25 (other +2.73). R22 step1600 is the **second** arm to pass 50-utt both
splits (after R21 data). 100-utt confirmation: `eval_n100.pbs`
(RUN_TAG=mech_stochp015_s2000 STEP=1600).

### R23 mix 0.05 — REJECT
step1600 16.843 / 20.341 (+1.70 / +1.36), loops 0/4; step2000 16.737 / 28.523
(20 loops). Reject.

### R24 LoRA-8 — REJECT
step1600 15.148 (tie) / 21.25 (+2.27 other), loops 0/1; step2000 15.678 /
24.432 (12/1). Reject; the adapter capacity did not recover `other` and base
training around it destabilised the pair.

### R22 100-utt paired confirmation (step1600) — weak/borderline pass

Control 100-utt 15.7546 / 19.9887; paired bootstrap 10 000, seed 0.

| split | R22 step1600 | Δ | 95% CI | better/worse |
|---|---:|---:|---|---|
| clean | **14.6490** | **−1.1056** | [−3.498, +1.368] | 25 / 33 (42 ties) |
| other | **19.6489** | **−0.3398** | [−2.585, +1.997] | 27 / 27 (46 ties) |

Both point estimates below control at 100 utt (loops 0/0), CIs include zero —
consistent with R21's weak confirmation. **R22 full-split clean** launched
(`20869`, exact-Q, 24 h) against full-C 17.021/22.884; `other` full split
pends a free slot. Neither R21 nor R22 is a strict CI-confirmed promotion yet.

### R22 full-split clean confirmation (2026-12-21)

Exact-Q semantics, n=2620 clean; control full-C `base3_full_clean_c/C_clean.json`
17.0211; candidate R22 step1600 = **13.582 clean**, Δ **−3.44**, paired 95% CI
**[−5.74, −1.45]** (CI excludes zero — statistically significant), loops 19 vs
203. **R22 full `other`** (n=2939, 24 h) launched (`21636`) against control
22.8841. If it confirms below 22.884 the 50-utt both-splits pass plus full
clean significance makes R22 the strongest promotion candidate; R21 remains
the other point-estimate winner.

### R22 full-split `other` confirmation (2026-12-21) and promotion decision

Exact-Q semantics (`--materialize-effective 1`), 320 ms, official protocol,
n=2939; control = `base3_full_other_c/C_other.json` (22.8837; deterministic
seed-0 full split). Paired bootstrap 10 000, seed 0.

| split | n | R22 step1600 | control C | Δ | paired 95% CI | loops (R22 vs ctrl) |
|---|---:|---:|---:|---:|---|---|
| clean | 2620 | **13.582** | 17.021 | **−3.44** | **[−5.74, −1.45]** | 19 vs 203 |
| other | 2939 | **21.136** | 22.884 | **−1.75** | [−4.36, +0.91] | 134 vs 358 |

Both full-split point estimates improve, loop truncations fall sharply on both
splits, and the full-clean improvement is statistically significant. The
full-`other` CI includes zero; the 100-utt paired CIs also include zero
(14.649 −1.11 / 19.649 −0.34). So R22 meets the point-estimate both-splits +
100-utt confirmation rule but **not** the R18 strict CI-excluding rule on
`other` (nor on either 100-utt split).

**Promotion decision:** R22 step1600 is the strongest confirmed research
candidate alongside R21 step2000 (R21: 50-utt 11.758/16.136, 100-utt
14.317/18.856, full 15.752/20.857; R22: 50-utt 14.089/17.500, 100-utt
14.649/19.649, full 13.582/21.136). Neither is promoted: the fixed gate
(≤3.74 clean / ≤6.11 other) is unmet, and the strict confirmation rule is not
met on both splits. The retained operating point / control artifacts remain
the b12 step1600 reference; both R21 and R22 are recorded as frontier points
and starting checkpoints for follow-ups (R27–R29).
