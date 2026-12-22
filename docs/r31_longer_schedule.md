# R31 — R27 recipe with a 3 000-step cosine schedule (pre-registration, 2026-12-22)

**Context.** R27 step2000 (clean-360 + U1 unfreeze) is the first strict
100-utt confirmed arm (13.322 / 19.026; 50-utt 12.606 / 16.477) and its
step2000 beat step1600 on both 50-utt splits (14.513/19.659 → 12.606/16.477).
Half-LR fresh-cosine continuations of the finished checkpoints destabilise
(R28/R29: loops / `other` blow-up), so testing "does more optimization help?"
requires a single longer schedule from the same init rather than a restart.

**Single variable.** `--steps 3000` (cosine stretched to 3 000 steps), all
else identical to R27. Checkpoints saved every 250; official 50-utt sweep at
states 2000/2400/2800/3000 clean+other (step2000 is an internal replicate of
R27 under the stretched schedule, not expected to match exactly).

**Acceptance.** Same 50-utt both-splits rule vs control (15.1483 / 18.9773,
loops ≤0/4) at the best state; to advance beyond R27 it must beat R27's
confirmed 100-utt pair (13.322 / 19.026) in point estimate on both splits,
then paired 100-utt confirmation vs control. Reject on either split worse or
loops up. Gate unchanged. Launcher `scripts/qat_stream_r31.pbs`.

## Results (2026-12-22) — REJECT (other worse)

Control 15.1483 / 18.9773 (loops 0/4); official 50-utt.

| state | clean | ΔC | other | ΔO | loops c/o | verdict |
|---|---:|---:|---:|---:|---:|---|
| 2000 | 13.665 | −1.48 | 20.227 | +1.25 | 0 / 0 | other worse |
| 2400 | **11.335** | **−3.81** | 21.932 | +2.95 | 0 / 0 | other worse |
| 2800 | 14.407 | −0.74 | 20.455 | +1.48 | 0 / 0 | other worse |
| 3000 | 13.242 | −1.91 | 18.636 | −0.34 | 0 / 0 | passes control, dominated by R27 (12.606/16.477) |

Stretching the cosine schedule to 3 000 steps yields clean gains (step2400
CI excludes zero) but worsens `other` at steps 2000–2800; only step3000
passes vs control (13.242/18.636, loops 0/0), and it is dominated by the
promoted R27 step2000 pair (12.606/16.477) on both splits. **Rejected /
dominated**; the 2 000-step schedule is retained.
