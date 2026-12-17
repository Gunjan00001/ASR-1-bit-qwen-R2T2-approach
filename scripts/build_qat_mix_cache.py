"""Build a local QAT cache from downloaded LibriSpeech parquet shards (R10).

Like ``scripts/build_qat_cache.py`` but reads local parquet shards (already
downloaded with ``huggingface_hub.hf_hub_download``) instead of streaming from
the Hub, and merges multiple sources (e.g. clean/train.360 + other/train.500)
into one deterministically shuffled cache.

The cache format matches the existing caches:
``{"meta": {...}, "utterances": [{"id", "text", "audio": float32 torch.Tensor}]}``.

Example::

    python scripts/build_qat_mix_cache.py \
        --source "clean360:/path/clean/train.360/*.parquet:20000" \
        --source "other500:/path/other/train.500/*.parquet:20000" \
        --seed 0 --out data/qat_mixed960_train_n40000.pt
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

SAMPLE_RATE = 16000


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source", action="append", required=True,
        help="label:parquet_glob:max_utts (repeatable).",
    )
    p.add_argument("--min-sec", type=float, default=0.5)
    p.add_argument("--max-sec", type=float, default=25.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--out", required=True)
    return p.parse_args()


def _decode_one(row: dict) -> tuple[str, str, np.ndarray] | None:
    raw = (row.get("audio") or {}).get("bytes")
    if raw is None:
        return None
    audio, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        import soxr

        audio = soxr.resample(audio, sr, SAMPLE_RATE).astype(np.float32)
    return str(row["id"]), str(row.get("text", "")), np.asarray(audio, dtype=np.float32)


def build_source(label: str, pattern: str, max_utts: int, *, min_sec: float, max_sec: float,
                 threads: int) -> tuple[list[dict], dict]:
    import pyarrow.parquet as pq

    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(pattern)
    kept: list[dict] = []
    seen = skipped = 0
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for path in files:
            if len(kept) >= max_utts:
                break
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=256, columns=["id", "text", "audio"]):
                rows = batch.to_pylist()
                results = list(pool.map(_decode_one, rows))
                for row, decoded in zip(rows, results):
                    seen += 1
                    if decoded is None:
                        skipped += 1
                        continue
                    duration = len(decoded[2]) / float(SAMPLE_RATE)
                    if duration < min_sec or duration > max_sec:
                        skipped += 1
                        continue
                    kept.append(
                        {
                            "id": decoded[0],
                            "text": decoded[1],
                            "audio": torch.from_numpy(decoded[2].copy()),
                        }
                    )
                    if len(kept) >= max_utts:
                        break
                print(
                    f"[{label}] kept {len(kept)}/{max_utts} seen {seen} skipped {skipped} "
                    f"({time.perf_counter() - started:.0f}s)",
                    flush=True,
                )
                if len(kept) >= max_utts:
                    break
    meta = {
        "label": label,
        "files": [Path(f).name for f in files],
        "requested": max_utts,
        "kept": len(kept),
        "seen": seen,
        "skipped": skipped,
    }
    return kept, meta


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    utterances: list[dict] = []
    source_meta = []
    per_source: list[tuple[int, int]] = []
    for spec in args.source:
        label, pattern, max_utts = spec.rsplit(":", 2)
        kept, meta = build_source(
            label, pattern, int(max_utts),
            min_sec=args.min_sec, max_sec=args.max_sec, threads=args.threads,
        )
        start = len(utterances)
        utterances.extend(kept)
        per_source.append((start, len(utterances)))
        source_meta.append(meta)
    # Deterministic shuffle so downstream first-N slices (aligned-n, train-n)
    # are mixes of both sources rather than one source's speakers.
    random.Random(args.seed).shuffle(utterances)
    durations = [len(u["audio"]) / float(SAMPLE_RATE) for u in utterances]
    meta = {
        "source": "local parquet (R10 data scale)",
        "sources": source_meta,
        "seed": args.seed,
        "kept": len(utterances),
        "total_audio_sec": float(sum(durations)),
        "total_hours": float(sum(durations) / 3600.0),
        "mean_sec": float(sum(durations) / max(1, len(durations))),
        "min_sec": args.min_sec,
        "max_sec": args.max_sec,
        "shuffled": True,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"meta": meta, "utterances": utterances}, out)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e9:.2f} GB) in {time.perf_counter() - started:.0f}s", flush=True)
    print(json.dumps(meta, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
