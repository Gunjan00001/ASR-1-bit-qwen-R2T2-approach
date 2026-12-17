# R7 coverage arms — embeddings and encoder (pre-registration, 2026-12-17)

**Context.** The canonical Base-3 artifact is **1,539,710,262 B (1.540 GB)**.
The ternary decoder is only 18.3% of it; 81.7% is non-ternary bf16 state, and
the two large blocks are the **tied embedding / LM head (~622 MB, 40.4%)** and
the **audio encoder (~604 MB, 39.2%)** (`docs/base3_compression_analysis.md`).
R7a (full encoder per-channel INT8) was rejected on `other` (+1.47) but proved
the hybrid path works and is worth ~302 MB. This preregistration attacks the
remaining 81.7% from both blocks.

Control: `qat_stream_aligned17b12/step1600.pt` — **15.1483 clean / 18.9773
other**, loops 0 / 4, 50-utt official protocol, 320 ms, LSP margin 3 + loop
truncation, A8 on (protocol of record). Gate unchanged: ≤3.74 / ≤6.11.

## Arms (one variable each)

| arm | variable | serialized-size effect on 1.540 GB |
|---|---|---|
| **E1** `emb8` | tied embedding / LM head symmetric per-vocab-row **INT8** fake-quant | −310.9 MB → **1.229 GB** (−20.2%) |
| **E2** `emb6` | same at **INT6** (codes 6-bit packed, fp16 row scales) | −388.7 MB → **1.151 GB** (−25.2%) |
| **E3** `encattn` | encoder **attention only** (96 of 144 projections) INT8 per-channel | −100.7 MB → **1.439 GB** (−6.5%) |
| **E4** `encffn` | encoder **FFN only** (48 of 144: fc1/fc2) INT8 per-channel | −201.4 MB → **1.338 GB** (−13.1%) |
| **E5** `encg128` | full encoder INT8 **per-group 128** (replaces R7a's per-channel grids) | −302 MB → **1.238 GB** (−19.6%) |
| **E6** combine | E1 + any accepted encoder arm (E3/E4/E5) | **≈0.93–1.13 GB** |

Size accounting is deterministic from shapes: embedding = 151,936 × 2,048 =
311,165,184 params (bf16 622,329,856 B; INT8 311,468,800 B; INT6 packed
233,677,568 B, incl. fp16 row scales). Encoder projection counts: 24 layers ×
{4 attn of 1024², 2 FFN of 1024×4096} = 302.0 M params (604 MB bf16).
The old "2.232 GB" figure double-counted the tied embedding; all numbers here
use the canonical 1.540 GB artifact.

## Implementation

- Embedding: `src/asr1bit/ptq/embedding.py` — `quantize_tied_embeddings(model,
  bits)` fake-quantizes every `embed_tokens` / `lm_head` weight in place
  (tied aliases share one Parameter, touched once). Evaluator flag
  `--embed-quant-bits {6,8}`; results JSON records `embed_quant_bits` and
  `embed_quant_report`.
- Encoder: existing PTQ hybrid (`--ptq-plan` + `--checkpoint`) with the
  new subset plans `artifacts/stage1/ptq_encoder8_{attn,ffn}_plan.json`
  (per-channel) or the full plan with `--ptq-granularity per_group
  --ptq-group-size 128`.
- Launcher: `scripts/eval_r7e.pbs` (`ARM=emb8|emb6|encattn|encffn|encg128`,
  optional `EMB_BITS`/`PTQ_PLAN`/`PTQ_GRANULARITY`/`PTQ_GROUP_SIZE`/`OUT_TAG`
  for E6). Outputs `artifacts/stage1/streaming_r7_e_<tag>_320_n50_{clean,other}.json`.

## Acceptance (same rule as R5–R8)

- **Accept** only if **both** 50-utt splits are within **+0.5 absolute WER**
  of the control (≤15.648 clean and ≤19.477 other), loops not increased,
  followed by a 100-utt paired confirmation with the same sign.
- **Reject** if either split exceeds the bound, loops rise, or training-side
  instability appears.
- A mixed result (target passes but other fails) is recorded as a frontier
  point only, not promoted. The gate is unchanged.
- E6 is run only from arms that passed E1–E5 individually (or, if none pass,
  only the single closest combination is reported as a negative).

## Stop rules

One evaluation per arm; no bit-width sweep beyond INT8/INT6. If neither
embedding bit-width passes, do not sweep INT4. If no encoder subset/grouping
passes, close encoder PTQ and record the coverage frontier as measured.

## Results (2026-12-17) — all four evaluated arms REJECT

Control b12/step1600: **15.1483 / 18.9773**, loops 0 / 4. Bound for accept:
≤ 15.648 clean and ≤ 19.477 other, loops not increased.

| arm | clean | ΔC | other | ΔO | loops c/o | artifact | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **E1 emb8** | 15.254 | +0.11 | 20.114 | **+1.14** | 4 / 2 | 1.229 GB (−20.2%) | reject |
| **E2 emb6** | 15.042 | −0.11 | 19.545 | **+0.57** | 0 / 6 | 1.151 GB (−25.2%) | reject |
| **E3 encattn** | 15.254 | +0.11 | 19.659 | **+0.68** | 0 / 2 | 1.439 GB (−6.5%) | reject |
| **E4 encg128** | 14.619 | −0.53 | 20.227 | **+1.25** | 0 / 4 | 1.238 GB (−19.6%) | reject |
| **E4 encffn** | 14.725 | −0.42 | 19.773 | **+0.80** | 0 / 3 | 1.338 GB (−13.1%) | reject |

**Verdict (final, five of five).** No arm is within the +0.5 `other` bound —
`other` regresses by +0.57 to +1.25 across every coverage extension. Some also increase loops
(emb8 clean 0→4; emb6 other 4→6). **Reject all four; E6 is not launched** (the
preregistered rule only runs the combination from arms that pass individually).
The pattern matches R7a (full encoder per-channel INT8: +1.47 `other`) and R5a:
extending quantization beyond the ternary decoder field consistently costs
`other` while `clean` holds or improves (best clean −0.53 at encg128).

The tied embedding is the most tolerant of the blocks tried (emb6: clean
−0.11, other +0.57 at 25% smaller), but still outside the pair rule. Coverage
of the non-ternary 81.7% is therefore measured, not adopted; no frontier point
in this sweep is promoted, and the retained 1.540 GB artifact stands.
