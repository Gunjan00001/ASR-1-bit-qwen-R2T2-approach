# R10 — data scale / new-domain data pool (pre-registration, 2026-12-17)

**Hypothesis.** Every 1.7B QAT arm to date trains on the **train-clean-100**
cache (28,539 utts, 100.6 h) and, within it, only the first `--train-n 2400`
standard + first `--aligned-n 6000` aligned utterances. Quantization damage is
the measured bottleneck; a training pool drawn from **speakers and acoustic
domains never seen by the recipe** (LibriSpeech train-clean-360 +
train-other-500) may reduce it, particularly on `test-other`.

This is the one large axis never exercised (cache building and alignment were
the blockers; `docs/research_consolidation_2026-12.md` §5.4 counted only
aligned-set size *within* clean-100, which saturated at 6–8k).

## Control (retained)

`qat_stream_aligned17b12/step1600.pt` — **15.1483 clean / 18.9773 other**
(50-utt official protocol, 320 ms, A8 on, loops 0 / 4), recipe: deep 9.85 base
`qat_17b_recover7`, lr 2.5e-6 cosine, 2 000 steps, 40-step delay, 6 000 aligned
targets (stride 2, lookahead 0 ms), mix 0.5, `op_max_samples 2400`,
`train-n 2400`, frozen teacher KL 0.05, ternary `decoder_attn_ffn`.

## R10-D1 — new-domain data pool (single variable: training data)

- **Cache:** `data/qat_mixed960_train_n6000.pt` — the first 6 000 utts of a
  40 000-utterance pool (20 000 from `clean/train.360` + 20 000 from
  `other/train.500`, shuffled seed 0; local-parquet build with
  `scripts/build_qat_mix_cache.py`, source shards downloaded from
  `openslr/librispeech_asr`). The 6 000-utt slice is what the recipe reads
  (`aligned-n 6000`, `train-n 2400`); it fits the 64 GB job RAM. The full
  40 000-utt / 136.98 h cache stays at `data/qat_mixed960_train_n40000.pt` for
  the D2 follow-up.
- **Same as b12 except the cache:** `--aligned-n 6000`, `--train-n 2400`,
  `--op-max-samples 2400`, mix 0.5, aligned stride/lookahead, steps, lr,
  delay, teacher, eval cadence all unchanged. The first 6 000 aligned utts and
  first 2 400 standard utts now come from the shuffled mixed pool (both
  sources), so no recipe size changes — only *which* data.
- **Alignment cost:** new utterance set → new `WordsCache` key; the trainer
  aligns the 6 000 in-job (~0.8 s/utt, ≈ 80 min) before QAT.
- **Launcher:** `scripts/qat_stream_r10_d1.pbs` (`mem=128gb` because the 32 GB
  cache is in host RAM; walltime 12 h). `--run-tag r10_d1` so the results JSON
  cannot overwrite the retained b12 record.
- **Evaluation:** official 50-utt states 1200 / 1600 / 2000 with
  `eval_r5.pbs` (`ARM=control`, `RUN_TAG=r10_d1`), clean + other.

**Accept.** Any state whose **clean and other are both strictly below**
15.1483 / 18.9773 with loops not increased (≤ 0 / 4), then 100-utt paired
confirmation with the same sign. **Reject** if either split is worse or loops
rise. Standard both-splits rule; gate ≤3.74/≤6.11 unchanged.

**Stop rule.** One dose (D1). If D1 wins, D2 = `aligned-n 12 000` from the
same mixed cache (the untouched aligned-size axis on *new* data) is the
declared follow-up. If D1 loses on either split, record the negative result
and do not sweep cache mixtures.

## Status ledger

- 2026-12-17: shards downloaded (10 × clean/train.360 + 9 × other/train.500,
  ~9 GB). Cache built: **40,000 utts / 136.98 h** (20,000 + 20,000, shuffled
  seed 0) → `data/qat_mixed960_train_n40000.pt` (31.6 GB, gitignored).

## Results (2026-12-19) — R10-D1 REJECT

Control b12/step1600: **15.1483 / 18.9773**, loops 0 / 4. Official 50-utt,
320 ms, A8 on, `quantized` condition.

| state | clean | ΔC | other | ΔO | loops c/o | verdict |
|---|---:|---:|---:|---:|---:|---|
| step 1600 | 16.949 | +1.80 | 22.045 | +3.07 | 0 / 0 | worse both |
| **step 2000** | **14.725** | **−0.42** | **24.659** | **+5.68** | 0 / 4 | split trade-off → reject |
| step 1200 | not evaluated (sweep hit 12 h walltime after 2000-clean) | | | | | |

The new-domain pool behaves exactly like the b12 line's own late state
(step 2000: 14.09 / 22.16): clean improves while `other` degrades at the end of
the cosine cycle, but here the `other` regression is much larger (+5.68 vs
+3.18). In-loop 20-utt guardrail at 2000 was 14.82 (control 13.88). No state
improves both splits.

**Verdict: REJECT under the both-splits rule.** Per the preregistered stop
rule (D1 loses on a split → do not sweep cache mixtures), **R10 is closed**
and the declared D2 (`aligned-n 12 000` on this pool) is not launched.

Engineering notes now in the record: dataset streaming is ~7.5 s/utt; local
presharded parquet builds a 40 k-utt/137 h float32 cache in minutes
(`scripts/build_qat_mix_cache.py`); the aligner pass for 6 000 utts took
~5.5 h under load — job kills lost the first attempt, fixed with atomic
`WordsCache(autosave_every=50)` and a `--resume`-aware launcher.
