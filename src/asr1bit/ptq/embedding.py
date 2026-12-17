"""R7 coverage — weight-only quantization of the tied token embedding / LM head.

The tied embedding (``thinker.model.embed_tokens.weight``, aliased by
``thinker.lm_head.weight``) is the single largest non-ternary tensor in the
model: 151,936 x 2,048 = 311,165,184 parameters = **622.3 MB bf16**, about
**40% of the canonical 1.540 GB Base-3 artifact** (``docs/base3_compression_analysis.md``).
Bandwidth on the ternary decoder is already spent; the embedding is the biggest
remaining storage lever.

Quantization rule (candidate, this module): symmetric **per-vocabulary-row**
``bits``-bit fake quantization. Each row (one token's embedding vector, also
one output channel of the tied LM head) gets its own absmax scale:
``scale = max|row| / (2^(bits-1) - 1)``, ``code = clamp(round(row/scale))``,
``dequant = code * scale``. 8-bit codes are 1 byte/param (311.5 MB incl. fp16
row scales); 6-bit packed codes are 0.75 byte/param (233.7 MB). Storage format
implementation is deferred until the accuracy cost is measured here.

The eval path quantizes-and-dequantizes the loaded weight in place (the same
fake-quant used by the PTQLinear arms). With tied weights only one tensor is
touched; both module aliases see the same Parameter object.
"""

from __future__ import annotations

import torch
from torch import nn

_SUFFIXES = ("embed_tokens", "lm_head")


def row_qmax(bits: int) -> int:
    """Largest symmetric code for a signed ``bits``-bit grid."""
    bits = int(bits)
    if bits < 2 or bits > 8:
        raise ValueError(f"bits must be in [2, 8], got {bits}")
    return (1 << (bits - 1)) - 1


def quantize_rows(weight: torch.Tensor, bits: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row fake quantization of a 2-D weight.

    Returns ``(dequantized, scales)`` where ``scales`` has shape ``(rows, 1)``.
    """
    if weight.ndim != 2:
        raise ValueError(f"expected a 2-D weight, got shape {tuple(weight.shape)}")
    qmax = row_qmax(bits)
    w = weight.detach()
    scale = (w.abs().amax(dim=1, keepdim=True) / qmax).clamp(
        min=torch.finfo(w.dtype).tiny
    )
    codes = torch.clamp(torch.round(w / scale), -qmax, qmax)
    return codes * scale, scale


def storage_bytes(vocab: int, hidden: int, bits: int) -> dict:
    """Serialized byte estimate for ``bits``-bit packed codes + fp16 row scales."""
    params = int(vocab) * int(hidden)
    code_bytes = (params * int(bits) + 7) // 8
    scale_bytes = int(vocab) * 2  # one fp16 scale per vocabulary row
    return {
        "params": params,
        "bf16_bytes": params * 2,
        "code_bytes": code_bytes,
        "scale_bytes": scale_bytes,
        "quant_bytes": code_bytes + scale_bytes,
        "saved_bytes": params * 2 - (code_bytes + scale_bytes),
    }


def quantize_tied_embeddings(model: nn.Module, bits: int = 8) -> dict:
    """Fake-quantize the token embedding and LM head weights in place.

    Finds every module whose qualified name ends in ``embed_tokens`` or
    ``lm_head`` (the Qwen3-ASR names are ``thinker.model.embed_tokens`` and
    ``thinker.lm_head``), collects the unique weight tensors (tied aliases are
    one tensor), and replaces each with its per-row quantized values.

    Returns a report: ``bits``, ``tensors`` (unique weights touched),
    ``modules`` (names seen), ``rows`` and ``params``.
    """
    names: list[str] = []
    weights: list[torch.Tensor] = []
    seen: set[int] = set()
    for name, module in model.named_modules():
        if not name.endswith(_SUFFIXES):
            continue
        weight = getattr(module, "weight", None)
        if weight is None:
            continue
        names.append(name)
        if id(weight) in seen:
            continue
        seen.add(id(weight))
        weights.append(weight)
    if not weights:
        raise ValueError("no embed_tokens / lm_head modules found to quantize")
    rows = 0
    params = 0
    with torch.no_grad():
        for weight in weights:
            quantized, _ = quantize_rows(weight, bits)
            weight.copy_(quantized)
            rows += int(weight.shape[0])
            params += int(weight.numel())
    return {
        "bits": int(bits),
        "tensors": len(weights),
        "modules": names,
        "rows": rows,
        "params": params,
    }
