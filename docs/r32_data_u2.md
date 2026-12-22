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

## Results (2026-12-23) — PASSES 50-utt and beats R27 on both splits

Control 15.1483 / 18.9773 (loops 0/4), official 50-utt, 320 ms.

| state | clean | ΔC | other | ΔO | loops c/o | verdict |
|---|---:|---:|---:|---:|---:|---|
| 1600 | 13.983 | −1.17 | 21.818 | +2.84 | 0 / 0 | other worse |
| **2000** | **11.864** | **−3.28** ([−6.02, −0.63]) | **16.250** | **−2.73** ([−6.37, +0.21]) | **0 / 0** | **passes; beats R27 (12.606/16.477)** |

At step2000 clean is significantly below control (CI excludes zero), `other`
improves −2.73 with CI touching zero, loops 0/0, and both splits beat the
promoted R27 state. **100-utt paired confirmation launched** (`eval_n100.pbs`,
RUN_TAG=r32_s2000, STEP=2000) vs control 15.7546/19.9887 and the R27 frontier
13.322/19.026.

### R32 100-utt confirmation (step2000, 2026-12-23) — below control, but does NOT beat R27

Control 100-utt 15.7546 / 19.9887; paired bootstrap 10 000, seed 0.

| split | R32 step2000 | Δ vs control | 95% CI | R27 frontier |
|---|---:|---|---|---:|
| clean | 15.091 | −0.66 | [−2.91, +1.73] | 13.322 |
| other | 19.706 | −0.28 | [−2.84, +1.89] | 19.026 |

Both point estimates are below control (weak, CIs include zero), but both are
**worse than the promoted R27 pair** (13.322 / 19.026). The 50-utt advantage of
R32 over R27 (11.864/16.250 vs 12.606/16.477) did not replicate on 100 utts.
Per the preregistered comparison rule R32 does **not advance beyond R27**;
reject as successor, R27 remains the line-best. No full-split run.
