# R19–R21 — next wave after the 100-utt confirmation (pre-registration, 2026-12-19)

**State after R18 (100-utt confirmation, control 15.7546 / 19.9887).**
- R16b (stochastic precision p=0.25): clean **13.32** (−2.43, CI excludes 0);
  other 22.71 (+2.72 → fails).
- R13 (prefix-state mix 0.1): clean **13.82** (−1.93, CI excludes 0); other
  20.50 (+0.51 → fails).
- R14-U1 (unfreeze embed/lm_head/norm): clean 14.54 (−1.22, CI touches 0);
  other 20.39 (+0.40 → fails).
- R12 (p=0.125): failed at 100 utt (other gain vanished; clean 24.10).
The clean-improving mechanisms are real but every one pays on `other`. This
wave targets that trade-off.

## R19 — annealed stochastic precision (`ARM=stochanneal`)

p starts at **0.25** (best clean) and anneals **linearly to 0** over the 2 000
steps (`--stochastic-precision 0.25 --stochastic-precision-final 0.0`), so
later steps are pure ternary — hypothesis: keep the clean benefit of p=0.25
while letting the model settle (avoiding the p=0.25 other penalty).
Single variable: the annealed schedule; b12 aligned recipe unchanged.

## R20 — R13 + R14 combination (`UNFREEZE_MODE=base` on the R13 launcher)

Prefix-state mix (0.1, rollout 300) **plus** unfreeze
`embed_tokens,lm_head,norm`. Both are robust clean-gainers with small other
cost at 100 utt; test whether the gains stack without the R17 destabilisation
(R17 used stochastic precision, not prefix-state).

## R21 — clean-360-only new-domain pool (R10b)

R10-D1 mixed `train-other-500` into a new-domain pool and lost badly on other
(+5.68) — a plausible confound is forced-aligner timestamps on noisy/other
audio producing bad streaming targets. R21 isolates the data effect with
**clean speakers only**: first 6 000 utts from `clean/train.360`
(`data/qat_clean360_train_n6000.pt`, 21.0 h, seed-0 shuffled build), same b12
recipe/counts, launcher `scripts/qat_stream_r10b.pbs` (`--run-tag r10b`).

## Common acceptance / stop

Control b12/step1600 15.1483 / 18.9773 (loops 0/4). Each arm: 50-utt state
sweep (1600/2000/1200, clean+other); **accept only if both splits strictly
below** with loops not increased, then R18-style 100-utt paired confirmation.
**Reject** on either split worse or loops increased. Gate ≤3.74/≤6.11
unchanged. One dose each; no parameter sweep without a pass.

## Results (2026-12-20)

Control 15.1483 / 18.9773 (loops 0/4).

| arm | state | clean | ΔC | other | ΔO | loops c/o | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| R19 anneal p 0.25→0 | 1600 | 16.102 | +0.95 | 18.636 | −0.34 | 4 / 0 | clean worse → reject |
| | 2000 | 17.479 | +2.33 | 21.023 | +2.05 | 1 / 0 | reject |
| R20 prefix+unfreeze | pending | | | | | | |
| R21 clean-360 | pending | | | | | | |

R19: annealing stochastic precision to zero loses the clean gain of the
fixed p=0.25 arm (13.32 at 100 utt) and only keeps a small other gain; fails
the both-splits rule (clean +0.95, loops 0→4). Reject. R14-U2 launched as the
declared follow-up in parallel (`20815`).

### R20, R21, U2 results (2026-12-20)

**R20 prefix-state + unfreeze — REJECT.**
| state | clean | ΔC | other | ΔO | loops c/o |
|---|---:|---:|---:|---:|---:|
| 1600 | 16.949 | +1.80 | 19.659 | +0.68 | 0 / 1 |
| 2000 | 14.831 | −0.32 | (eval stopped) | — | 12 / — |
Both splits worse at 1600; step2000 clean carries 12 loops (loops up). Reject.
The R13+R14 stack destabilises like R17: individual clean-gainers do not
compose.

**R14-U2 (unfreeze audio tower too) — REJECT.**
| state | clean | ΔC | other | ΔO | loops c/o |
|---|---:|---:|---:|---:|---:|
| 1600 | 14.513 | −0.63 | 20.795 | +1.82 | 0 / 1 |
Clean improves but other regresses +1.82 (worse than U1's +0.23) → reject.
U1 (embed/norm only) remains the better high-precision scope.

**R21 clean-360-only — sweep running** (`eval_r5`, RUN_TAG=r10b; states
1600/2000/1200). Training in-loop at 1500: guardrail 10.59, offline ternary
11.33.

### R21 clean-360-only — FIRST BOTH-SPLITS WIN (50 utt, provisional pending 100-utt)

| state | clean | ΔC | other | ΔO | loops c/o |
|---|---:|---:|---:|---:|---:|
| **1600** | **12.500** | **−2.65** | **16.477** | **−2.50** | 0 / 0 |
| 2000 | pending | | pending | | |

Clean-360-only new-domain cache (6 000 utts, 21.0 h; same b12 recipe/counts):
**both splits strictly below the control**, loops 0/0 ≤ control 0/4. This is
the first arm since retention to pass the 50-utt both-splits rule. **R18-style
100-utt paired confirmation launched** (`eval_n100.pbs`, RUN_TAG=r10b,
STEP=1600, job `20833`); control 100-utt 15.7546 / 19.9887. Promotion requires
this confirmation. The R10-D1 loss was therefore the `other/train.500` half,
not new-domain clean speakers.

### R21 100-utt confirmation at step 1600 (2026-12-20)

Control 100-utt 15.7546 / 19.9887. Paired bootstrap 10 000 resamples, seed 0.

| split | R21 step1600 | Δ vs control | 95% CI | better/worse utts |
|---|---:|---:|---|---|
| clean | **15.1465** | **−0.6081** | [−2.707, +1.613] | 21 / 36 (43 ties) |
| other | **19.6489** | **−0.3398** | [−2.679, +1.904] | 23 / 27 (50 ties) |

Both 100-utt point estimates are below the 100-utt control, but both
bootstrap CIs include zero (the 50-utt margin does not fully replicate at the
harder 100-utt set). Under the R21 prereg wording ("100-utt paired
confirmation") this is a **weak confirmation**; under R18's stricter CI rule
it is **not confirmed**. Step-2000 is the better 50-utt state (clean 11.758)
and its official `other` plus 100-utt confirmation are running (`20829`,
`20842`); the final promotion decision waits on those.

### R21 step-2000 official 50-utt (2026-12-20)

| state | clean | ΔC | other | ΔO | loops c/o |
|---|---:|---:|---:|---:|---:|
| 1600 | 12.500 | −2.65 | 16.477 | −2.50 | 0 / 0 |
| **2000** | **11.758** | **−3.39** | **16.136** | **−2.84** | 0 / 0 |

Step 2000 dominates step 1600 on both splits. **100-utt paired confirmation
for step 2000** running (`20842`, control 15.7546 / 19.9887); step-1600
confirmation was weak (deltas −0.61 / −0.34, CIs include 0).

### R21 step-2000 100-utt confirmation (2026-12-20)

Control 100-utt 15.7546 / 19.9887; paired bootstrap 10 000, seed 0.

| split | R21 step2000 | Δ | 95% CI | better/worse utts |
|---|---:|---:|---|---|
| clean | **14.3173** | **−1.4373** | [−3.301, +0.436] | 19 / 37 (44 ties) |
| other | **18.8562** | **−1.1325** | [−3.681, +1.505] | 19 / 31 (50 ties) |

Both point estimates improve (larger than step-1600's −0.61/−0.34), but the
paired CIs still include zero (same caveat as R18: the strict CI-excluding rule
is not met, the point-estimate both-below rule is). R21 is therefore the
**candidate**, not yet a promotion. **Full-split confirmation launched**:
`20843` clean n=2 620 and `20844` other n=2 939, exact-Q semantics
(`--materialize-effective 1`) against the committed control full C artifacts
**17.021 / 22.884** (24 h walltime each).


## R25 — clean-360 pool replication and scaling (pre-registration, 2026-12-20)

After R21's 50-utt both-splits win (step2000 **11.758 / 16.136**; 100-utt
point estimates −1.44 / −1.13 but CIs include 0), two single-variable data
follow-ups on the same 12,000-utt clean-360 cache (9.6 GB, 43 h):

- **R25a — resampled 6 000** (`RUN_TAG=r25a_s2000, ALIGNED_N=6000`): identical
  training counts to R21 (aligned-n 6000, op-max-samples 2400, train-n 2400)
  but drawn from the shuffled 12k pool — tests whether the R21 gain survives a
  different clean-360 sample (robustness/replication).
- **R25b — wider aligned pool** (`RUN_TAG=r25b_s2000, ALIGNED_N=12000`): all
  12k in the aligner candidate pool, same op/train budget (2400/2400) — tests
  whether more unseen clean speakers at fixed training budget helps further.

Acceptance identical: 50-utt sweep states 1600/2000/1200; both splits strictly
below 15.1483 / 18.9773, loops not increased (≤0/4), then 100-utt paired
confirmation vs 15.7546 / 19.9887. Reject if either split worse or loops rise.
Launcher `scripts/qat_stream_r25.pbs` (24 h walltime; aligner WordsCache
autosave/resume applies if a job is killed during the long alignment).

### R21 full-split confirmation (2026-12-21)

Exact-Q semantics (`--materialize-effective 1`), 320 ms, official protocol,
n=2620 clean / n=2939 other; control = `base3_full_{clean,other}_c` full-C
artifacts (17.0211 / 22.8841; deterministic seed-0 full splits).

| split | n | R21 step2000 | control | Δ | paired 95% CI | loops (R21 vs ctrl) |
|---|---:|---:|---:|---:|---|---|
| clean | 2620 | **15.752** | 17.021 | **−1.27** | [−4.40, +2.25] | 93 vs 203 |
| other | 2939 | **20.857** | 22.884 | **−2.03** | [−4.27, +0.07] | 112 vs 358 |

Both full-split point estimates improve and loop truncations drop ~2–3×, but
both paired CIs include zero (the other CI upper bound +0.07 just crosses).
So R21 remains a **point-estimate full-split winner, not a CI-confirmed one**;
the official control full-C artifact is not replaced.

### R25a / R25b results (2026-12-20/21, official 50-utt)

Control 15.1483 / 18.9773 (loops 0/4). Both clean-360 pool arms were run with
the same b12 recipe/counts over the 12,000-utt clean-360 cache.

| arm | state | clean | ΔC | other | ΔO | loops c/o | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **R25a** resampled 6k (`ALIGNED_N=6000`) | 1600 | 13.347 | −1.80 | 19.318 | +0.34 | 0/0 | other worse |
| | **2000** | **12.394** | **−2.75** | **18.409** | **−0.57** | **0/0** | **passes both splits → 100-utt confirmation** |
| **R25b** aligned pool 12k | 1600 | 14.195 | −0.95 | 20.568 | +1.59 | 1/0 | other worse |
| | **2000** | **13.983** | **−1.17** | **18.295** | **−0.68** | **0/0** | **passes both splits → 100-utt confirmation** |
| **R26** clean-360 + p=.15 combo | 1600 | 12.606 | −2.54 | 23.750 | +4.77 | 0/0 | reject (`other`) |

R21 remains the strongest of the clean-360 family (step2000 11.758/16.136).
R25a shows the new-domain gain replicates on a resampled 6k pool (both splits
at step2000); R25b shows the wider 12k aligned pool also passes but does not
beat R21. R26 confirms combinations destabilise (`other` +4.77). 100-utt
confirmations for R25a/R25b launched (`21733`, `21734`).

### R25a/R25b 100-utt confirmations (2026-12-21)

Control 100-utt 15.7546 / 19.9887; paired bootstrap 10 000, seed 0.

| arm | split | WER | Δ | 95% CI | loops |
|---|---|---:|---:|---|---:|
| **R25a** | clean | 14.3726 | −1.38 | [−3.24, +0.46] | 0 |
| | other | 20.1019 | **+0.11** | [−2.10, +2.36] | 0 |
| **R25b** | clean | 24.9309 | **+9.18** | [−0.05, +21.74] | 73 |
| | other | 19.1959 | −0.79 | [−3.44, +1.75] | 0 |

**R25a: not confirmed** (clean improves, other +0.11 at 100 utt). **R25b:
reject** (clean blow-up with 73 loop truncations on the 100-utt set; its 50-utt
step2000 pass did not survive). R21 remains the clean-360 candidate with both
splits below at 50 and 100 utts.
