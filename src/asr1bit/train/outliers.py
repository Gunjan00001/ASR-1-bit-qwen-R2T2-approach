"""R11 — outlier-channel protection for ternary BitLinear layers.

LLM and ASR weight matrices contain a few output channels whose rows carry
much larger magnitudes than the rest. Under a per-tensor ternary scale those
rows both (a) dominate the scale and (b) lose the most information when
quantized. Keeping the top ``frac`` rows by L2 norm at full precision per layer
removes them from the quantized grid and restores them exactly, at a small
storage cost (e.g. 2% of rows at 2 bytes/param vs 2 bits/param).

This is *structured* mixed precision by output channel; earlier measured
mixed-precision arms were whole-layer (k_proj fp16, 12.5%/25% co-training) and
the quantizer-side work; neither kept per-layer outlier rows.
"""

from __future__ import annotations

import torch

from asr1bit.bitlinear import BitLinear


def select_outlier_rows(model, frac: float) -> dict:
    """Choose the top-``frac`` output rows by L2 norm for every BitLinear.

    Selection is deterministic from the current shadow weights and is stored in
    each layer's ``outlier_rows`` buffer (saved in checkpoints). Calling with
    ``frac <= 0`` clears all masks. Returns a summary dict.
    """
    frac = float(frac)
    layers = 0
    rows = 0
    total_params = 0
    with torch.no_grad():
        for module in model.modules():
            if not isinstance(module, BitLinear):
                continue
            layers += 1
            k = round(module.out_features * frac) if frac > 0 else 0
            k = min(max(k, 0), module.out_features)
            if k == 0:
                module.outlier_rows = torch.empty(0, dtype=torch.long)
                continue
            norms = module.weight.detach().float().norm(dim=1)
            idx = torch.topk(norms, k).indices.sort().values.to(torch.long)
            module.outlier_rows = idx.cpu()
            rows += k
            total_params += k * module.in_features
    return {"frac": frac, "layers": layers, "rows": rows, "params": total_params}


def outlier_row_count(model) -> int:
    """Total number of protected rows currently set on the model."""
    return sum(
        int(m.outlier_rows.numel())
        for m in model.modules()
        if isinstance(m, BitLinear)
    )
