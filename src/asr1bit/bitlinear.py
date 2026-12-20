"""BitLinear: drop-in replacement for ``nn.Linear`` with a bit-width switch.

Stage 1, T1.2. Holds fp32 shadow weights updated via a straight-through
estimator (STE), quantizes weights on the forward pass, and optionally
quantizes activations to INT8 (absmax, per-token).

``learnable_scale=True`` adds a BitNet b1.58-style learnable dequantization
gain (per-tensor or per-group, log-parameterized so it stays strictly positive,
initialized to ``mean|W|``). The rounding grid uses the detached scale while
gradients flow exactly to the scale parameter.

Locked interface: ``BitLinear(in_dim, out_dim, bit_width, quantize_activations)``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from asr1bit.quant import (
    canonical_ternary_codes,
    canonical_ternary_scale,
    dequantize_weights,
    expand_group_offset,
    iterative_ternary_scale,
    quantize_2bit,
    quantize_binary,
    quantize_int4,
    quantize_ternary,
    quantize_ternary_asymmetric,
)

_TERNARY_INITS = ("meanabs", "iterative")

_TERNARY_WIDTHS = (1.58, "ternary")
_TWO_BIT_WIDTHS = (2.0, "2bit")
_FOUR_BIT_WIDTHS = (4.0, "4bit", "int4")


def absmax_quantize_activations(x: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """Per-token absmax INT8 quantization (straight-through friendly)."""
    qmax = 2 ** (bits - 1) - 1
    scale = x.abs().amax(dim=-1, keepdim=True) / qmax
    scale = scale.clamp(min=torch.finfo(x.dtype).tiny)
    return torch.clamp(torch.round(x / scale), -qmax, qmax) * scale


class BitLinear(nn.Module):
    """Linear layer with a quantized forward and an fp32 shadow weight.

    Supported grids: binary (``bit_width=1``), ternary (``1.58``), signed int4
    (``4.0``, 16 levels), and the four-level 2-bit mode (``2.0``).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bit_width: float = 1,
        quantize_activations: bool = True,
        group_size: int | None = None,
        bias: bool = False,
        learnable_scale: bool = False,
        stochastic: bool = False,
        ternary_offset: bool = False,
        ternary_init: str = "meanabs",
        lora_rank: int = 0,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bit_width = bit_width
        self.quantize_activations = quantize_activations
        self.group_size = group_size
        self.learnable_scale = learnable_scale
        self.stochastic = stochastic
        # R5 quantizer variants (ternary only). ``ternary_offset`` dequantizes
        # gamma*q + mu with the per-group mean mu; ``ternary_init`` selects the
        # starting grid (one-shot mean|W| or iterative ternary fitting).
        # Inference cache: when ``weight`` has been replaced by its exact
        # effective Q (materialize_effective_weights / packed loader), the
        # forward uses it directly instead of re-quantizing every call.
        self._effective_cached = False
        # R11 outlier protection: rows (output channels) kept at full precision.
        # Set by select_outlier_rows(); saved/loaded with checkpoints.
        self.register_buffer("outlier_rows", torch.empty(0, dtype=torch.long), persistent=False)
        self.ternary_offset = ternary_offset
        if ternary_init not in _TERNARY_INITS:
            raise ValueError(
                f"ternary_init must be one of {_TERNARY_INITS}, got {ternary_init!r}"
            )
        self.ternary_init = ternary_init
        # Progressive QAT ramp: 0 = full precision, 1 = fully quantized.
        self.alpha = 1.0
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        # R24: optional LoRA branch on the quantized projection (QLoRA-style).
        # B is zero-initialized so the model starts exactly at the base model.
        self.lora_rank = int(lora_rank or 0)
        if self.lora_rank > 0:
            self.lora_scale = 1.0
            self.lora_a = nn.Parameter(torch.empty(self.lora_rank, in_features))
            self.lora_b = nn.Parameter(torch.zeros(out_features, self.lora_rank))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        else:
            self.lora_scale = 0.0
            self.register_parameter("lora_a", None)
            self.register_parameter("lora_b", None)
        if learnable_scale:
            # Log-parameterized scale: ``weight_scale`` holds log(gamma), so the
            # effective scale stays strictly positive and updates are
            # multiplicative (BitNet-style tensor-wise learnable scale).
            self.weight_scale = nn.Parameter(torch.zeros(self._scale_shape()))
            self._init_weight_scale()
        else:
            self.register_parameter("weight_scale", None)

    def _scale_shape(self) -> tuple[int, ...]:
        """Shape of the learnable scale: scalar per-tensor, ``(groups, 1)`` grouped."""
        if self.group_size is None:
            return ()
        if self.weight.numel() % self.group_size != 0:
            raise ValueError(
                f"group_size {self.group_size} must divide weight numel {self.weight.numel()}"
            )
        return (self.weight.numel() // self.group_size, 1)

    def gamma(self) -> torch.Tensor:
        """Effective positive dequantization scale (exp of the log parameter)."""
        return self.weight_scale.exp().clamp(min=1e-8, max=1.0)

    def _init_weight_scale(self) -> None:
        """Re-initialize the log-scale for the selected precision.

        Ternary/binary keep the established ``mean|W|`` initialization.  A
        signed int4 grid uses the LSQ step-size initialization
        ``2*mean|W| / sqrt(7)`` per tensor or group.  This is an initialization
        choice, not an extra training objective or schedule.
        """
        if self.weight_scale is None:
            return
        with torch.no_grad():
            weight = self.weight.detach()
            if self.bit_width in _FOUR_BIT_WIDTHS:
                # LSQ initialization for signed int4 (Qp=7), not max/8:
                # 2*mean|W|/sqrt(7).  This is independent of the ternary
                # checkpoint's learned scale and avoids the outlier-dominated
                # step that made the corrected pilot unstable.
                if self.group_size is None:
                    value = 2.0 * weight.abs().mean().reshape(()) / (7.0 ** 0.5)
                else:
                    value = (
                        2.0
                        * weight.reshape(-1, self.group_size).abs().mean(dim=1, keepdim=True)
                        / (7.0 ** 0.5)
                    )
            elif self.bit_width in _TERNARY_WIDTHS and self.ternary_init == "iterative":
                value = iterative_ternary_scale(weight, self.group_size)
                if self.group_size is not None:
                    value = value.reshape(-1, 1)
            elif self.group_size is None:
                value = weight.abs().mean().reshape(())
            else:
                value = weight.reshape(-1, self.group_size).abs().mean(dim=1, keepdim=True)
            self.weight_scale.copy_(value.clamp(min=1e-8).log())

    def _quantized_weight(self) -> torch.Tensor:
        if self._effective_cached:
            return self.weight
        if self.learnable_scale:
            gamma = self.gamma()
            round_stochastic = self.stochastic and self.training
            offset = None
            if self.bit_width in _TERNARY_WIDTHS and self.ternary_offset:
                qw, _, offset = quantize_ternary_asymmetric(
                    self.weight, self.group_size, gamma=gamma.detach(), stochastic=round_stochastic
                )
            elif self.bit_width in _TERNARY_WIDTHS:
                qw, _ = quantize_ternary(
                    self.weight, self.group_size, gamma=gamma.detach(), stochastic=round_stochastic
                )
            elif self.bit_width in _TWO_BIT_WIDTHS:
                qw, _ = quantize_2bit(self.weight, self.group_size, gamma=gamma.detach())
            elif self.bit_width in _FOUR_BIT_WIDTHS:
                qw, _ = quantize_int4(self.weight, self.group_size, gamma=gamma.detach())
            else:
                qw, _ = quantize_binary(self.weight, self.group_size, stochastic=round_stochastic)
            dequantized = dequantize_weights(qw, gamma, self.group_size)
            if offset is not None:
                dequantized = dequantized + expand_group_offset(
                    offset, self.weight, self.group_size
                )
        else:
            round_stochastic = self.stochastic and self.training
            offset = None
            if self.bit_width in _TERNARY_WIDTHS and self.ternary_offset:
                qw, scale, offset = quantize_ternary_asymmetric(
                    self.weight, self.group_size, stochastic=round_stochastic
                )
            elif self.bit_width in _TERNARY_WIDTHS:
                qw, scale = quantize_ternary(self.weight, self.group_size, stochastic=round_stochastic)
            elif self.bit_width in _TWO_BIT_WIDTHS:
                qw, scale = quantize_2bit(self.weight, self.group_size)
            elif self.bit_width in _FOUR_BIT_WIDTHS:
                qw, scale = quantize_int4(self.weight, self.group_size)
            else:
                qw, scale = quantize_binary(self.weight, self.group_size, stochastic=round_stochastic)
            dequantized = dequantize_weights(qw, scale, self.group_size)
            if offset is not None:
                dequantized = dequantized + expand_group_offset(
                    offset, self.weight, self.group_size
                )
        if self.outlier_rows.numel():
            rows = self.outlier_rows.to(self.weight.device)
            dequantized = torch.index_copy(
                dequantized, 0, rows, self.weight.index_select(0, rows)
            )
        # Progressive ramp: alpha=0 is full precision, alpha=1 fully quantized.
        blended = (1.0 - self.alpha) * self.weight + self.alpha * dequantized
        # STE: forward uses the blended value, gradient flows to the shadow.
        output = self.weight + (blended - self.weight).detach()
        if self.learnable_scale:
            # Zero in forward, exact gradient for the scale in backward.
            scale_term = self.alpha * dequantized
            output = output + (scale_term - scale_term.detach())
        return output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.quantize_activations:
            quantized = absmax_quantize_activations(x)
            x = x + (quantized - x).detach()
        if self._effective_cached:
            # ``weight`` is already the exact effective Q (no shadow math).
            out = F.linear(x, self.weight, self.bias)
        else:
            out = F.linear(x, self._quantized_weight(), self.bias)
        if self.lora_a is not None:
            out = out + F.linear(F.linear(x, self.lora_a), self.lora_b) * self.lora_scale
        return out

    @classmethod
    def from_linear(cls, linear: nn.Linear, **kwargs) -> BitLinear:
        """Build a BitLinear copying ``linear``'s weights/bias on its device."""
        layer = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            **kwargs,
        ).to(device=linear.weight.device)
        return layer.load_from_linear(linear)

    def load_from_linear(self, linear: nn.Linear) -> BitLinear:
        """Copy weights (and bias) from ``linear`` into this layer."""
        with torch.no_grad():
            self.weight.copy_(linear.weight.detach().float())
            if self.bias is not None and linear.bias is not None:
                self.bias.copy_(linear.bias.detach().float())
        self._init_weight_scale()
        return self

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bit_width={self.bit_width}, quantize_activations={self.quantize_activations}, "
            f"group_size={self.group_size}, learnable_scale={self.learnable_scale}, "
            f"ternary_offset={self.ternary_offset}, ternary_init={self.ternary_init}, "
            f"lora_rank={self.lora_rank}"
        )


def materialize_effective_weights(model: nn.Module) -> int:
    """Replace each BitLinear shadow ``W`` with its effective ``Q`` in memory.

    This is an opt-in inference diagnostic, not a change to the default path.
    It makes the model evaluate exactly ``Q`` instead of the original STE
    expression ``W + (Q - W)``.

    Codes and gamma are produced by :func:`asr1bit.quant.canonical_ternary_codes`
    and :func:`asr1bit.quant.canonical_ternary_scale`, the same functions used
    by Base-3 packing and loading.  Returns the number of modified modules.
    """
    count = 0
    with torch.no_grad():
        for module in model.modules():
            if not isinstance(module, BitLinear):
                continue
            if module.weight_scale is None:
                raise ValueError(
                    "canonical materialization requires learnable_scale=True "
                    "on every BitLinear"
                )
            codes = canonical_ternary_codes(
                module.weight, module.weight_scale.detach(), module.group_size
            )
            gamma = canonical_ternary_scale(
                module.weight_scale.detach(),
                dtype=module.weight.dtype,
                device=module.weight.device,
            )
            effective = dequantize_weights(
                codes.to(dtype=module.weight.dtype), gamma, module.group_size
            )
            module.weight.copy_(effective)
            module.alpha = 1.0
            module.stochastic = False
            # Exact-Q forward from here on: skip per-call re-quantization.
            module._effective_cached = True
            count += 1
    return count
