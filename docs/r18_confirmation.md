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

## Results (2026-12-19) — none confirmed

Control 100-utt: **15.7546 / 19.9887**; paired bootstrap 10 000 resamples, seed 0.

| arm | clean | ΔC (95% CI) | other | ΔO (95% CI) | outcome |
|---|---:|---|---:|---|---|
| R16b p=0.25 | **13.32** | **−2.43 [−4.67, −0.17]** | 22.71 | +2.72 [−1.00, +6.84] | clean confirmed; other worse → not confirmed |
| R13 prefix-state | **13.82** | **−1.93 [−3.42, −0.52]** | 20.50 | +0.51 [−1.10, +2.30] | clean confirmed; other worse → not confirmed |
| R14-U1 unfreeze | 14.54 | −1.22 [−2.54, +0.00] | 20.39 | +0.40 [−0.80, +1.72] | borderline clean (CI touches 0); other worse → not confirmed |
| R12 p=0.125 | 24.10 | +8.35 [−2.70, +29.24] | 20.16 | +0.17 [−2.83, +3.35] | 50-utt other gain vanished; clean blow-ups on the extra 50 → not confirmed |

**Conclusion.** At 100 utts the only statistically robust gains are **clean-only**
(R16b −2.43, R13 −1.93, both CI excluding zero) and every clean-gain arm pays
on `other` (+0.4 to +2.7). R12's 50-utt `other` gain did not replicate
(+0.17 at 100 utts; its clean also degrades badly on the extended set — some
utterances outside the 50-utt subset collapse). **No arm is confirmed; no
promotion.** The clean improvements are real signals but do not move the
gate; `other` remains the hard split. CI JSONs: `artifacts/stage1/ci/`.
