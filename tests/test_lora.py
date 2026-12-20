"""Tests for R24 LoRA branch on BitLinear."""

import argparse
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from asr1bit.bitlinear import BitLinear
from asr1bit.train.checkpoints import load_checkpoint, save_checkpoint
from asr1bit.train.qat import freeze_non_bitlinear

TRAINER = Path(__file__).resolve().parents[1] / "scripts" / "run_stage1_qat.py"
EVAL = Path(__file__).resolve().parents[1] / "scripts" / "eval_streaming.py"


def _layer(lora_rank=0):
    torch.manual_seed(0)
    layer = BitLinear(8, 4, bit_width=1.58, learnable_scale=True,
                      quantize_activations=False, lora_rank=lora_rank)
    with torch.no_grad():
        layer.weight.copy_(torch.randn(4, 8) * 0.1)
    return layer


class TestLora:
    def test_zero_init_matches_base_forward(self):
        base = _layer(0)
        lora = _layer(2)
        with torch.no_grad():
            lora.weight.copy_(base.weight)
            lora.weight_scale.copy_(base.weight_scale)
        x = torch.randn(3, 8)
        assert torch.allclose(base(x), lora(x), atol=1e-6)

    def test_nonzero_b_adds_expected_delta(self):
        layer = _layer(2)
        with torch.no_grad():
            layer.lora_b.copy_(torch.randn(4, 2))
        x = torch.randn(3, 8)
        base_out = F.linear(x, layer._quantized_weight(), layer.bias)
        delta = F.linear(F.linear(x, layer.lora_a), layer.lora_b) * layer.lora_scale
        assert torch.allclose(layer(x), base_out + delta, atol=1e-6)

    def test_freeze_enables_lora_and_base_params(self):
        layer = _layer(2)
        freeze_non_bitlinear(layer)
        assert layer.weight.requires_grad
        assert layer.weight_scale.requires_grad
        assert layer.lora_a.requires_grad
        assert layer.lora_b.requires_grad

    def test_lora_params_round_trip_checkpoint(self, tmp_path):
        layer = _layer(2)
        with torch.no_grad():
            layer.lora_b.copy_(torch.randn(4, 2))
        freeze_non_bitlinear(layer)
        path = tmp_path / "lora.pt"
        save_checkpoint(path, layer, 5, argparse.Namespace(lora_rank=2))
        restored = _layer(2)
        freeze_non_bitlinear(restored)
        load_checkpoint(path, restored)
        assert torch.allclose(restored.lora_b, layer.lora_b)

    def test_default_rank_is_zero_and_off(self):
        layer = _layer(0)
        assert layer.lora_a is None and layer.lora_b is None
        assert layer(torch.randn(2, 8)).shape == (2, 4)


def _parse(script: Path, name: str, argv: list[str]):
    sys.path.insert(0, str(script.parent))
    spec = importlib.util.spec_from_file_location(name, script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    old = sys.argv
    sys.argv = argv
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            return module.parse_args()
    finally:
        sys.argv = old


def test_cli_defaults():
    args = _parse(TRAINER, "trainer_lora_test", ["run_stage1_qat.py", "--steps", "1"])
    assert args.lora_rank == 0
    args = _parse(EVAL, "eval_lora_test", ["eval_streaming.py"])
    assert args.lora_rank == 0
