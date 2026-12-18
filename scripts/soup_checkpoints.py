"""R15 — weight-space checkpoint soup (post-hoc, no training).

Average the trainable shadow tensors (and learnable log-scales) of several
checkpoints that share the b12 recipe/base, then evaluate the averaged model
through the normal evaluator (it has the standard ``shadows`` format).

Weights are combined as ``sum_i w_i * theta_i / sum_i w_i`` over the fp32
shadows. ``outlier_rows`` masks are kept only if every input carries an
identical mask for that module.

Usage::

    python scripts/soup_checkpoints.py \
        --checkpoint data/checkpoints/qat_stream_aligned17b12/step1600.pt:0.5 \
        --checkpoint data/checkpoints/qat_stream_r10_d1/step2000.pt:0.5 \
        --out data/checkpoints/soup_a/step1600.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def build_soup(specs: list[tuple[str, float]]) -> dict:
    """Return a checkpoint payload averaging ``(path, weight)`` pairs."""
    if not specs:
        raise ValueError("need at least one checkpoint")
    total = sum(float(w) for _, w in specs)
    if total <= 0:
        raise ValueError("weights must sum to a positive value")
    acc: dict[str, torch.Tensor] = {}
    dtypes: dict[str, torch.dtype] = {}
    masks: dict[str, torch.Tensor] | None = None
    config = None
    step = 0
    for path, weight in specs:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if config is None:
            config = payload.get("config")
            step = int(payload.get("step", 0))
        w = float(weight) / total
        masks_here = payload.get("outlier_rows", {}) or {}
        if masks is None:
            masks = {k: v.clone() for k, v in masks_here.items()}
        else:
            same = set(masks) == set(masks_here) and all(
                torch.equal(masks[k], masks_here[k]) for k in masks
            )
            if not same:
                masks = {}
        for name, tensor in payload.get("shadows", {}).items():
            t = tensor.detach().float()
            if name not in acc:
                acc[name] = t * w
                dtypes[name] = tensor.dtype
            else:
                if acc[name].shape != t.shape:
                    raise ValueError(f"shape mismatch for {name}: {shape_str(acc[name])} vs {shape_str(t)}")
                acc[name] += t * w
    shadows = {name: acc[name].to(dtypes[name]) for name in acc}
    return {"step": step, "config": config, "shadows": shadows, "outlier_rows": masks or {}}


def shape_str(t: torch.Tensor) -> str:
    return "x".join(str(s) for s in tuple(t.shape))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", action="append", required=True,
                   help="path:weight (repeat)")
    p.add_argument("--out", required=True)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    specs = []
    for spec in args.checkpoint:
        path, weight = spec.rsplit(":", 1)
        specs.append((path, float(weight)))
    soup = build_soup(specs)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(soup, out)
    print(f"wrote soup {out} ({len(soup['shadows'])} tensors)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
