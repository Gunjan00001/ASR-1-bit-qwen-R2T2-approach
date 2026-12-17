"""Calibrated post-training quantization prototype.

This package is deliberately separate from the QAT path.  It provides
weight-only affine quantization, deterministic activation observers, a
sensitivity-guided bit allocation, and reconstruction diagnostics.  It does
**not** claim a WER result: no packed PTQ inference path has been validated.
"""

from __future__ import annotations

from .allocation import AllocationPlan, LayerProfile, greedy_allocation
from .calibration import ActivationObserver, CalibrationSpec, collect_activation_stats
from .embedding import quantize_rows, quantize_tied_embeddings, storage_bytes
from .inference import (
    PTQLinear,
    PTQSpec,
    load_ptq_plan,
    load_ptq_state_dict,
    ptq_state_dict,
    replace_ptq_layers,
)
from .quantization import QuantizedWeight, pack_codes, quantize_weight, unpack_codes

__all__ = [
    "ActivationObserver",
    "AllocationPlan",
    "CalibrationSpec",
    "LayerProfile",
    "PTQLinear",
    "PTQSpec",
    "QuantizedWeight",
    "collect_activation_stats",
    "greedy_allocation",
    "load_ptq_plan",
    "load_ptq_state_dict",
    "pack_codes",
    "ptq_state_dict",
    "quantize_rows",
    "quantize_tied_embeddings",
    "quantize_weight",
    "replace_ptq_layers",
    "storage_bytes",
    "unpack_codes",
]
