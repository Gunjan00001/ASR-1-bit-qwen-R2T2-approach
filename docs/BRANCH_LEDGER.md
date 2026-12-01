# Branch ledger — consolidation record (2026-12-01)

The repository ran many per-experiment branches. They were consolidated into
`quant-methods` so that **no commit, file or result exists only on a deleted
branch**. This ledger records where every branch's content lives.

## Kept

| branch | role |
|---|---|
| `main` | trunk; advances only when a stage gate passes (`rules.md` R4) |
| `quant-methods` | current work branch; now contains every line below |

## Merged (unique content preserved in history)

| branch | tip merged | merge commit | what it carried |
|---|---|---|---|
| `state-distill` | `22c0d53` | `ce14c79` | `src/asr1bit/train/state_distill.py`, `tests/test_state_distill.py`, trainer `--state-distill-*` flags, the 7-arm matrix, cost-aware sweeps, legacy CSV rows |
| `bonsai-quant` | `94f3e7b` | `c5053e7` | `src/asr1bit/rotate.py`, `tests/test_rotate.py`, `scripts/bonsai_pack_measure.py`, `scripts/bonsai_weight_diag.{py,pbs}`, trackers |

Both are **no-fast-forward merges**, so the branch tips remain explicit
ancestors of `quant-methods` (verified with `git merge-base --is-ancestor`).
Experiment outcomes are unchanged: state distillation is NO-GO and the bonsai
rotation direction stays closed; the merges preserve provenance, not promotions.

## Retained (separate, unrelated history — cannot be merged)

| branch | why kept |
|---|---|
| `wav2vec2-stateful-streaming` (remote only) | different root commit (`2ce29d4`), no merge base with `quant-methods`; a separate wav2vec2 streaming project pushed into this repo. Kept as the head of that line. |

## Deleted (fully contained: zero unique commits)

| branch | tip (ancestor of `quant-methods`) | why safe |
|---|---|---|
| `next-experiments` | `90979e9` | 0 commits not already reachable |
| `quant-recovery` | `742b5d1` | 0 commits not already reachable |
| `stage-1` | `bdcf58a` | 0 commits not already reachable |
| `stage-0` (remote only) | `a79a1ef` | 0 commits not already reachable |
| `wav2vec2-streaming-final` (remote only) | `f4b5327` (48 commits) | fully contained in `wav2vec2-stateful-streaming` (which adds 2) |

A branch name is a pointer; deleting these pointers removes no history. All
their commits stay in `git log quant-methods`.

## Archival note

The legacy 24-column next-experiments matrix (151 rows, old schema) was
superseded on the working branch by the current 23-column curated table. It is
kept in-tree at
`docs/archive/experiment_results_next_experiments_2026-10.csv` (source
`22c0d53`) so the working tree does not depend on git history to read it.

## Verification commands

```bash
git merge-base --is-ancestor <tip> quant-methods   # exit 0 == preserved
git log --oneline quant-methods --grep='<subject>' # spot-check tip commit
```
