"""Tests for the R5 ternary quantizer variants (asymmetric offset + iterative grid)."""

import importlib.util
import sys
from pathlib import Path

import torch

from asr1bit.bitlinear import BitLinear
from asr1bit.quant import (
    dequantize_weights,
    expand_group_offset,
    iterative_ternary_scale,
    quantize_ternary,
    quantize_ternary_asymmetric,
)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_streaming.py"
TRAINER = Path(__file__).resolve().parents[1] / "scripts" / "run_stage1_qat.py"


def _biased_weight(rows: int = 8, cols: int = 16, shift: float = 0.12) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    base = torch.randn(rows, cols, generator=generator) * 0.1
    return base + shift


class TestIterativeTernaryScale:
    def test_returns_scalar_per_tensor_and_grouped_shape(self):
        weight = torch.randn(4, 8)
        assert iterative_ternary_scale(weight).shape == ()
        grouped = iterative_ternary_scale(weight, group_size=4)
        assert grouped.shape == (8, 1)

    def test_never_worse_than_meanabs_on_heavy_tails(self):
        generator = torch.Generator().manual_seed(3)
        weight = torch.randn(16, 128, generator=generator) * 0.1
        weight[0, :8] *= 20.0  # outliers, the case the one-shot mean cannot fit
        meanabs = weight.abs().mean()
        iterative = iterative_ternary_scale(weight)
        q_mean, _ = quantize_ternary(weight, gamma=meanabs)
        q_iter, _ = quantize_ternary(weight, gamma=iterative)
        err_mean = (weight - dequantize_weights(q_mean, meanabs)).pow(2).mean()
        err_iter = (weight - dequantize_weights(q_iter, iterative)).pow(2).mean()
        assert err_iter <= err_mean

    def test_codes_stay_ternary(self):
        weight = _biased_weight()
        scale = iterative_ternary_scale(weight)
        codes, _ = quantize_ternary(weight, gamma=scale)
        assert set(codes.unique().tolist()) <= {-1.0, 0.0, 1.0}


class TestAsymmetricTernary:
    def test_biases_are_recovered_better_than_symmetric(self):
        weight = _biased_weight()
        q, gamma, mu = quantize_ternary_asymmetric(weight)
        asymmetric = dequantize_weights(q, gamma) + expand_group_offset(mu, weight)
        symmetric_q, symmetric_gamma = quantize_ternary(weight)
        symmetric = dequantize_weights(symmetric_q, symmetric_gamma)
        err_asym = (weight - asymmetric).pow(2).mean()
        err_sym = (weight - symmetric).pow(2).mean()
        assert err_asym < err_sym

    def test_codes_stay_ternary(self):
        weight = _biased_weight()
        q, _, _ = quantize_ternary_asymmetric(weight)
        assert set(q.unique().tolist()) <= {-1.0, 0.0, 1.0}

    def test_per_row_offset_is_used_for_per_tensor_scale(self):
        # Rows have different means; a per-row offset (not one global scalar)
        # must recover a per-tensor asymmetric grid.
        generator = torch.Generator().manual_seed(7)
        weight = torch.randn(6, 32, generator=generator) * 0.1
        weight += torch.linspace(-0.3, 0.3, 6).reshape(-1, 1)
        q, gamma, mu = quantize_ternary_asymmetric(weight)
        assert mu.shape == (6, 1)
        reconstructed = dequantize_weights(q, gamma) + expand_group_offset(mu, weight)
        symmetric_q, symmetric_gamma = quantize_ternary(weight)
        symmetric = dequantize_weights(symmetric_q, symmetric_gamma)
        assert (weight - reconstructed).pow(2).mean() < (weight - symmetric).pow(2).mean()

    def test_group_offset_broadcast_matches_weight_shape(self):
        weight = torch.randn(6, 8)
        _, _, mu = quantize_ternary_asymmetric(weight, group_size=4)
        assert mu.shape == (12, 1)
        expanded = expand_group_offset(mu, weight, group_size=4)
        assert expanded.shape == weight.shape

    def test_gamma_mismatch_raises(self):
        weight = torch.randn(4, 8)
        try:
            quantize_ternary_asymmetric(weight, group_size=4, gamma=torch.tensor([1.0]))
        except ValueError as exc:
            assert "scales" in str(exc)
        else:  # pragma: no cover
            raise AssertionError("expected ValueError")


class TestBitLinearVariants:
    def test_offset_forward_uses_biased_dequantization(self):
        torch.manual_seed(0)
        layer = BitLinear(16, 8, bit_width=1.58, quantize_activations=False,
                          learnable_scale=True, ternary_offset=True)
        layer.weight.data = _biased_weight(8, 16)
        out = layer(torch.ones(1, 16))
        expected = dequantize_weights(
            quantize_ternary_asymmetric(
                layer.weight, gamma=layer.gamma().detach()
            )[0],
            layer.gamma(),
        ) + expand_group_offset(
            quantize_ternary_asymmetric(layer.weight, gamma=layer.gamma().detach())[2],
            layer.weight,
        )
        assert torch.allclose(out, expected.sum(dim=1).unsqueeze(0), atol=1e-5)

    def test_iterative_init_sets_scale(self):
        torch.manual_seed(0)
        layer = BitLinear(16, 8, bit_width=1.58, learnable_scale=True,
                          ternary_init="iterative")
        expected = iterative_ternary_scale(layer.weight)
        assert torch.allclose(layer.gamma(), expected, atol=1e-6)

    def test_offset_only_applies_to_ternary(self):
        layer = BitLinear(8, 4, bit_width=4.0, learnable_scale=True,
                          ternary_offset=True)
        # int4 still trains; there is no offset path but forward must not fail.
        assert layer(torch.randn(2, 8)).shape == (2, 4)

    def test_invalid_init_rejected(self):
        try:
            BitLinear(8, 4, ternary_init="bogus")
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("expected ValueError")


class TestReinitialize:
    def test_refits_only_ternary_learnable_layers(self):
        from asr1bit.train.qat import reinitialize_ternary_scales

        ternary = BitLinear(16, 8, bit_width=1.58, learnable_scale=True)
        int4 = BitLinear(16, 8, bit_width=4.0, learnable_scale=True)
        # Pretend a checkpoint overwrote the grid with an arbitrary value.
        with torch.no_grad():
            ternary.weight_scale.fill_(0.5)
        count = reinitialize_ternary_scales(ternary, ternary_init="iterative")
        assert count == 1
        expected = iterative_ternary_scale(ternary.weight)
        assert torch.allclose(ternary.gamma(), expected, atol=1e-6)
        # int4 layers are untouched.
        with torch.no_grad():
            int4.weight_scale.fill_(0.5)
        assert reinitialize_ternary_scales(int4) == 0
        assert torch.allclose(int4.weight_scale, torch.tensor(0.5))


def _load_script(path: Path, name: str):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _parse(module, argv):
    import contextlib
    import io

    original = sys.argv
    sys.argv = argv
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            return module.parse_args()
    finally:
        sys.argv = original


class TestCliContract:
    def test_trainer_flags_default_off(self):
        module = _load_script(TRAINER, "run_stage1_qat_r5_test")
        args = _parse(module, ["run_stage1_qat.py", "--steps", "1"])
        assert args.ternary_offset == 0
        assert args.ternary_init == "meanabs"

    def test_eval_flags_default_off(self):
        module = _load_script(SCRIPT, "eval_streaming_r5_test")
        args = _parse(module, ["eval_streaming.py"])
        assert args.ternary_offset == 0
        assert args.ternary_init == "meanabs"
