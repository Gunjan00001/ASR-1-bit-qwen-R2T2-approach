# R32 — R27 recipe + audio-tower unfreeze (U2) (pre-registration, 2026-12-22)

**Context.** R27 (clean-360 data + U1 unfreeze `embed_tokens,lm_head,norm`) is
the new promoted line-best (50 utt 12.606/16.477; 100 utt 13.322/19.026;
full exact-Q 13.887/19.890 with both full CIs excluding zero). R14-U2
(additionally unfreezing `audio_tower`) was rejected on the old clean-100
recipe (50 utt 14.513/20.795, other +1.82), but that was without the clean-360
data that gave R27 its large `other` gain. R30 (teacher KL 0.1) and R31
(3 000-step schedule) did not improve the R27 recipe (R30 clean loops rose
18–20; R31 other worsened). R32 asks whether high-precision adaptation of the
audio encoder stacks with the R27 data + U1 win.

**Single variable.** `--unfreeze-patterns "embed_tokens,lm_head,norm,audio_tower"`
(all else identical to R27: clean-360 6 000 cache, 2 000 steps, lr 2.5e-6
cosine, teacher KL 0.05). Launcher `scripts/qat_stream_r32.pbs`.

**Acceptance.** 50-utt states 1600/1800/2000 clean+other; both splits strictly
below control 15.1483 / 18.9773, loops not increased (≤0/4), then 100-utt
paired confirmation vs 15.7546 / 19.9887 and comparison to the R27 frontier
(50 utt 12.606/16.477; 100 utt 13.322/19.026). Reject on either split worse,
loops up, or failure to beat R27 pointwise on both 100-utt splits. Gate
unchanged. One dose.
