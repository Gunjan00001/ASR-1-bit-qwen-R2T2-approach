# R16 — stochastic-precision dose follow-up (pre-registration, 2026-12-19)

**Signal being followed.** R12 (stochastic precision, p=0.125, per-layer
per-step fp) is the closest reading to date: step-1600 clean **15.1483** (WER
tie with control), other **18.068** (−0.91), while both fixed-schedule
co-training doses at comparable budget were worse on clean
(12.5 %: 16.53/18.30; 25 %: 16.31/17.39). It fails the strict acceptance
(clean not strictly below, clean loops 0→1, CER worse both splits), so it is a
signal, not a promotion.

**Arms (one variable: p, all else identical to the b12 aligned recipe).**
- **R16a — p = 0.0625** (6.25 % layer-steps fp)
- **R16b — p = 0.25** (25 % layer-steps fp — half the budget of one full fp step
  per 2 steps; distinct from co-training which is whole-model every Nth step)

Deliberately bracketing p=0.125 rather than a fine sweep.

**Cartesian consequences (pre-registered).** If p=0.0625 restores strictly
better clean while keeping the other gain, take it; if p=0.25 pushes other
further at clean cost, the pair frontier is explicit and no promotion without
both splits. Combination with R14 (unfreeze high-precision parts) is a
separate preregistration only after R14 reports.

**Controls / acceptance.** Control b12/step1600: 15.1483 / 18.9773, loops 0/4.
Sweep states 1600/2000/1200, 50-utt clean+other; accept only if both splits are
strictly below and loops are not increased (≤ 0/4), then 100-utt paired
confirmation; reject otherwise. Gate unchanged.

**Cost.** Same as R12: 2 000 steps (~2.7 h) + sweep per arm; launcher
`scripts/qat_stream_mech.pbs` (`ARM=stochp00625|stochp025`).
