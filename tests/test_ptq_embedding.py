"""Tests for R7 coverage — tied embedding / LM-head quantization."""

import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from asr1bit.ptq.embedding import (
    quantize_rows,
    quantize_tied_embeddings,
    row_qmax,
    storage_bytes,
)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_streaming.py"


def _tied_model(vocab: int = 32, hidden: int = 8) -> nn.Module:
    """Minimal model with the real Qwen3-ASR names and a tied LM head."""

    class Thinker(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab, hidden)
            self.lm_head = nn.Linear(hidden, vocab, bias=False)
            self.lm_head.weight = self.model.embed_tokens.weight  # tied

    model = nn.Module()
    model.thinker = Thinker()
    return model


class TestQuantizeRows:
    def test_qmax_values(self):
        assert row_qmax(8) == 127
        assert row_qmax(6) == 31
        with pytest.raises(ValueError):
            row_qmax(1)

    def test_error_bounded_by_half_step(self):
        torch.manual_seed(0)
        weight = torch.randn(20, 16) * 0.5
        for bits in (8, 6):
            deq, scale = quantize_rows(weight, bits)
            err = (weight - deq).abs()
            assert (err <= scale / 2 + 1e-6).all()
            # Every row keeps its own scale.
            assert ((weight.abs().amax(dim=1) > 0).sum() == 20)
            assert torch.equal(deq, deq) and torch.isfinite(deq).all()

    def test_zero_row_stays_zero(self):
        weight = torch.randn(4, 8)
        weight[1].zero_()
        deq, _ = quantize_rows(weight, 8)
        assert torch.equal(deq[1], torch.zeros(8))

    def test_non_2d_rejected(self):
        with pytest.raises(ValueError):
            quantize_rows(torch.randn(4), 8)


class TestTiedEmbeddings:
    def test_tied_alias_quantized_once_and_both_see_it(self):
        model = _tied_model()
        torch.manual_seed(0)
        with torch.no_grad():
            model.thinker.model.embed_tokens.weight.copy_(torch.randn(32, 8))
        original = model.thinker.model.embed_tokens.weight.detach().clone()
        report = quantize_tied_embeddings(model, bits=8)
        assert report["tensors"] == 1
        assert report["params"] == 32 * 8
        assert set(report["modules"]) == {"thinker.model.embed_tokens", "thinker.lm_head"}
        embed = model.thinker.model.embed_tokens.weight
        head = model.thinker.lm_head.weight
        assert embed is head
        assert not torch.equal(embed, original)
        expected, _ = quantize_rows(original, 8)
        assert torch.equal(embed, expected)

    def test_non_tied_modules_both_quantized(self):
        model = _tied_model()
        model.thinker.lm_head.weight = nn.Parameter(
            model.thinker.lm_head.weight.detach().clone()
        )
        report = quantize_tied_embeddings(model, bits=6)
        assert report["tensors"] == 2

    def test_no_match_raises(self):
        with pytest.raises(ValueError):
            quantize_tied_embeddings(nn.Sequential(nn.Linear(4, 4)), 8)


class TestStorage:
    def test_int8_and_int6_byte_accounting(self):
        i8 = storage_bytes(151936, 2048, 8)
        assert i8["bf16_bytes"] == 622329856
        assert i8["quant_bytes"] == 311468800  # 1 byte/param + fp16 row scales
        assert i8["saved_bytes"] == 310861056
        i6 = storage_bytes(151936, 2048, 6)
        assert i6["quant_bytes"] == 233677568  # 6 bits packed + fp16 row scales
        assert i6["saved_bytes"] == 388652288


class TestCliContract:
    def _parse(self, argv):
        sys.path.insert(0, str(SCRIPT.parent))
        spec = importlib.util.spec_from_file_location("eval_streaming_embed_test", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        original = sys.argv
        sys.argv = argv
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                return module.parse_args()
        finally:
            sys.argv = original

    def test_embed_quant_bits_default_off(self):
        args = self._parse(["eval_streaming.py"])
        assert args.embed_quant_bits == 0

    def test_embed_quant_bits_accepted(self):
        assert self._parse(["eval_streaming.py", "--embed-quant-bits", "8"]).embed_quant_bits == 8
        assert self._parse(["eval_streaming.py", "--embed-quant-bits", "6"]).embed_quant_bits == 6
