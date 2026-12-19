# R18 — 100-utt paired confirmation of the near-miss arms (pre-registration, 2026-12-19)

**Why.** At the fixed 50-utt subset four new-mechanism arms moved one split
without satisfying the strict both-splits rule, and none of the 50-utt deltas
had a bootstrap CI excluding zero. The project's confirmation standard is the
fixed **100-utt** subset (same deterministic IDs, seed 0,
`docs/eval_utterance_ids.json`). Control 100-utt:
`artifacts/stage1/streaming_b12_step1600_n100_{clean,other}.json` —
**15.7546 / 19.9887** (loops 0/4).

**Arms (best state = step 1600, fixed before evaluation).**
- R14-U1 — `mech_unfreeze_s2000/step1600.pt` (50-utt: 13.877 / 19.205)
- R12 — `mech_stochprecision_s2000/step1600.pt` (50-utt: 15.148 / 18.068)
- R13 — `r13_s2000/step1600.pt` (50-utt: 13.983 / 19.432)
- R16b — `mech_stochp025_s2000/step1600.pt` (50-utt: 13.771 / 21.705)

**Protocol.** `scripts/eval_n100.pbs` — official 320 ms, A8 on, 32
tokens/chunk, LSP margin 3 + loop truncation, `n=100`, `quantized` condition;
paired bootstrap (`scripts/compare_wer.py`, 10 000 resamples, seed 0) against
the 100-utt control; outputs
`artifacts/stage1/streaming_<tag>_n100_step1600_<split>.json`.

**Interpretation rules (pre-registered).**
- An arm is **confirmed** only if both 100-utt splits are below the control
  AND at least one split's paired 95 % CI excludes zero. Confirmed arms do
  not change the gate (≤3.74/≤6.11) — they become evidence for a follow-up.
- An arm is **not confirmed** if either split is worse, or the CIs include
  zero on both. Record and close.
- No promotion, no further dose from this pass.
