"""Tests for R11 outlier-row protection and R12 stochastic precision."""

import argparse
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import torch
from torch import nn

from asr1bit.bitlinear import BitLinear
from asr1bit.train.checkpoints import load_checkpoint, save_checkpoint
from asr1bit.train.outliers import outlier_row_count, select_outlier_rows
from asr1bit.train.qat import apply_stochastic_precision

TRAINER = Path(__file__).resolve().parents[1] / "scripts" / "run_stage1_qat.py"
EVAL = Path(__file__).resolve().parents[1] / "scripts" / "eval_streaming.py"


def _layer(rows: int = 8, cols: int = 4, **kw) -> BitLinear:
    torch.manual_seed(0)
    layer = BitLinear(cols, rows, bit_width=1.58, learnable_scale=True,
                      quantize_activations=False, **kw)
    with torch.no_grad():
        layer.weight.copy_(torch.randn(rows, cols) * 0.1)
    return layer


class TestOutlierRows:
    def test_selects_top_norm_rows(self):
        layer = _layer(rows=8)
        with torch.no_grad():
            layer.weight[3].mul_(10.0)
            layer.weight[6].mul_(5.0)
        report = select_outlier_rows(layer, 0.25)
        assert report["rows"] == 2
        assert layer.outlier_rows.tolist() == [3, 6]
        assert outlier_row_count(layer) == 2
        # Clearing on frac<=0
        select_outlier_rows(layer, 0.0)
        assert outlier_row_count(layer) == 0

    def test_protected_rows_use_full_precision_in_forward(self):
        layer = _layer(rows=8)
        with torch.no_grad():
            layer.weight[0].mul_(8.0)  # a clear outlier row
        select_outlier_rows(layer, 1 / 8)  # top-1 row by norm
        assert layer.outlier_rows.tolist() == [0]
        layer.alpha = 1.0
        x = torch.ones(1, 4)
        out = layer(x)
        # Expected: row 0 uses the raw shadow weight; the others use gamma*q.
        from asr1bit.quant import dequantize_weights, quantize_ternary

        q, _ = quantize_ternary(layer.weight, gamma=layer.gamma().detach())
        deq = dequantize_weights(q, layer.gamma())
        deq[0] = layer.weight[0]
        expected = x @ deq.T
        assert torch.allclose(out, expected, atol=1e-5)

    def test_masks_persist_through_checkpoint(self, tmp_path):
        layer = _layer(rows=8)
        with torch.no_grad():
            layer.weight[2].mul_(10.0)
        select_outlier_rows(layer, 0.25)
        rows = layer.outlier_rows.clone()
        path = tmp_path / "ckpt.pt"
        save_checkpoint(path, layer, 10, argparse.Namespace(outlier_frac=0.25))
        restored = _layer(rows=8)
        load_checkpoint(path, restored)
        assert restored.outlier_rows.tolist() == rows.tolist()

    def test_legacy_checkpoint_without_masks_loads(self, tmp_path):
        layer = _layer(rows=4)
        path = tmp_path / "legacy.pt"
        torch.save({"step": 5, "config": {}, "shadows": {"weight": layer.weight.detach().cpu()}}, path)
        restored = _layer(rows=4)
        load_checkpoint(path, restored)
        assert outlier_row_count(restored) == 0


class TestStochasticPrecision:
    def test_prob_one_makes_every_layer_fp(self):
        model = nn.Sequential(_layer(), _layer())
        # nn.Sequential wraps a single BitLinear at index 0; use a module list-like
        model = nn.ModuleList([_layer(), _layer()])
        for m in model:
            m.alpha = 1.0
        n = apply_stochastic_precision(model, 1.0, alpha=1.0)
        assert n == 2
        assert all(m.alpha == 0.0 for m in model)

    def test_prob_zero_is_noop(self):
        model = nn.ModuleList([_layer(), _layer()])
        for m in model:
            m.alpha = 1.0
        assert apply_stochastic_precision(model, 0.0, alpha=1.0) == 0
        assert all(m.alpha == 1.0 for m in model)

    def test_fraction_is_used_when_not_sampled(self, monkeypatch):
        model = nn.ModuleList([_layer(), _layer()])
        monkeypatch.setattr(torch, "rand", lambda *a, **k: torch.tensor(0.99))
        assert apply_stochastic_precision(model, 0.1, alpha=0.5) == 0
        assert all(m.alpha == 0.5 for m in model)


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


class TestCliContract:
    def test_trainer_defaults(self):
        args = _parse(TRAINER, "trainer_r11_test", ["run_stage1_qat.py", "--steps", "1"])
        assert args.outlier_frac == 0.0
        assert args.stochastic_precision == 0.0

    def test_eval_defaults(self):
        args = _parse(EVAL, "eval_r11_test", ["eval_streaming.py"])
        assert args.outlier_frac == 0.0


def test_mix_prefix_examples_replaces_share_and_keeps_size():
    from asr1bit.train.samples import mix_prefix_examples, select_evenly

    aligned = [{"id": f"a{i}"} for i in range(100)]
    rollout = [{"id": f"r{i}"} for i in range(40)]
    mixed = mix_prefix_examples(aligned, rollout, 0.1)
    assert len(mixed) == 100
    prefix = [x for x in mixed if x["id"].startswith("r")]
    assert len(prefix) == 10
    assert len([x for x in mixed if x["id"].startswith("a")]) == 90
    # Deterministic and equal to the evenly-spaced rollout subsample.
    assert prefix == select_evenly(rollout, 10)
    # No-op cases.
    assert mix_prefix_examples(aligned, [], 0.1) == aligned
    assert mix_prefix_examples(aligned, rollout, 0.0) == aligned


def test_trainer_prefix_cli_flags():
    args = _parse(TRAINER, "trainer_r13_test", ["run_stage1_qat.py", "--steps", "1"])
    assert args.prefix_rollout_n == 0
    assert args.prefix_mix_frac == 0.1


def test_unfreeze_named_parameters_restores_selected_high_precision_parts():
    from asr1bit.train.qat import freeze_non_bitlinear, unfreeze_named_parameters

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(16, 8)
            self.model.norm = nn.LayerNorm(8)
            self.other = nn.Linear(8, 8)
            self.bl = BitLinear(8, 8, bit_width=1.58, learnable_scale=True)

    model = M()
    freeze_non_bitlinear(model)
    assert not model.model.embed_tokens.weight.requires_grad
    assert not model.model.norm.weight.requires_grad
    assert not model.other.weight.requires_grad
    assert model.bl.weight.requires_grad and model.bl.weight_scale.requires_grad
    added = unfreeze_named_parameters(model, ["embed_tokens", "norm"])
    assert added == 16 * 8 + 8 + 8  # embedding + LN weight/bias
    assert model.model.embed_tokens.weight.requires_grad
    assert model.model.norm.weight.requires_grad
    assert not model.other.weight.requires_grad
    assert model.bl.weight.requires_grad
    assert unfreeze_named_parameters(model, []) == 0


def test_trainer_unfreeze_patterns_cli_default():
    args = _parse(TRAINER, "trainer_r14_test", ["run_stage1_qat.py", "--steps", "1"])
    assert args.unfreeze_patterns == ""


def test_trainer_stochastic_final_default():
    args = _parse(TRAINER, "trainer_r19_test", ["run_stage1_qat.py", "--steps", "1"])
    assert args.stochastic_precision_final is None
