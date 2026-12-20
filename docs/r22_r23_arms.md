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
