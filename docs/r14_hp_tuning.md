# R14 — unfreeze high-precision components during QAT (pre-registration, 2026-12-19)

**Untried structural lever.** Every QAT run to date calls
`freeze_non_bitlinear` unconditionally: only the 196 ternary decoder
projections (shadows + learnable scales, 1.409 B params) train; the tied
embedding/LM head, all LayerNorms and the audio encoder stay frozen at their
pretrained values. In low-bit QAT literature (BitNet, VibeVoice-ASR-BitNet)
the high-precision components remain *trained* while the low-bit weights are
quantized. Letting them adapt can absorb quantization noise without changing
the deployed precision or storage (those components stay bf16).

**Single variable.** `--unfreeze-patterns` (new trainer flag; comma-separated
name substrings passed to `unfreeze_named_parameters` after the freeze step).
Everything else is the b12 aligned recipe from `qat_17b_recover7` (2 000 steps,
lr 2.5e-6 cosine, 6 000 aligned, mix 0.5, teacher KL 0.05, 64 GB job).

- **U1 — `embed_tokens,lm_head,norm`**: tied token embedding/LM head (~311 M
  params, one tied Parameter) + every LayerNorm weight/bias. ~+0.32 B trainable
  params → gradients + AdamW states ≈ +5 GB RAM.
- **U2 — U1 + `audio_tower`**: adds the ~313 M-param audio encoder
  (≈ +5 GB more). Launched only if U1 shows a signal (or as a separate
  preregistered check if memory allows).

Unfrozen parameters receive the same lr (part of the recipe); they are saved in
checkpoints automatically by `shadow_state` (it stores every `requires_grad`
parameter) and restored by `load_checkpoint` at eval — the evaluator builds the
same names, so no eval flag is needed.

**Control:** b12 `aligned17b12/step1600` — 15.1483 / 18.9773, loops 0/4.

**Accept:** any state (1200/1600/2000) with **both** 50-utt splits strictly
below 15.1483 / 18.9773 and loops not increased (≤ 0/4), then a 100-utt paired
confirmation (same sign). **Reject** if either split is worse or loops rise.
Gate unchanged. Stop: one dose U1; U2 is the declared follow-up only if U1
passes or is within noise on one split.

**Tools/tests.** `unfreeze_named_parameters` in `asr1bit/train/qat.py`, trainer
flag, `scripts/qat_stream_mech.pbs` (`ARM=unfreeze|unfreeze_tower`), tests in
`tests/test_r11_r12_mechanisms.py`.
