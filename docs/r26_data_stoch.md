# R26 — clean-360 data + stochastic precision p=0.15 (pre-registration, 2026-12-20)

**Rationale.** Two independent single-variable arms pass the 50-utt both-splits
rule and keep both 100-utt point estimates below control:
- R21 clean-360-only new-domain data (step2000: 50-utt **11.758 / 16.136**;
  100-utt 14.317 / 18.856 vs 15.755 / 19.989, CIs include 0).
- R22 stochastic precision p=0.15 (step1600: 50-utt **14.089 / 17.500**;
  100-utt 14.649 / 19.649 vs 15.755 / 19.989, CIs include 0).

Prior combinations destabilised (R17 unfreeze+stoch; R20 prefix+unfreeze), but
neither combined two both-splits point-winners. R26 tests the additive
hypothesis with the same b12 recipe/counts: clean-360 6000 cache +
`--stochastic-precision 0.15`, 2 000 steps from `qat_17b_recover7/last.pt`.

**Acceptance.** 50-utt sweep states 1600/2000/1200 clean+other; both splits
strictly below 15.1483 / 18.9773, loops not increased (≤0/4), then 100-utt
paired confirmation vs 15.7546 / 19.9887. Reject on either split worse or
loops rise. Gate ≤3.74/≤6.11 unchanged. Launcher `scripts/qat_stream_r26.pbs`;
queued behind the current 5 running slots.
