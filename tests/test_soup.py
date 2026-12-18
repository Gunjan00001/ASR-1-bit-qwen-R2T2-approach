"""Tests for R15 shadow-weight checkpoint soup."""

import importlib.util
from pathlib import Path

import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "soup_checkpoints.py"


def _load():
    spec = importlib.util.spec_from_file_location("soup_checkpoints_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(path, shadows, masks=None, step=10):
    payload = {"step": step, "config": {"x": 1}, "shadows": shadows}
    if masks is not None:
        payload["outlier_rows"] = masks
    torch.save(payload, path)
    return str(path)


def test_weighted_average_is_exact(tmp_path):
    mod = _load()
    a = _write(tmp_path / "a.pt", {"w": torch.tensor([1.0, 3.0]), "s": torch.tensor(2.0)})
    b = _write(tmp_path / "b.pt", {"w": torch.tensor([3.0, 5.0]), "s": torch.tensor(4.0)})
    soup = mod.build_soup([(a, 0.25), (b, 0.75)])
    assert torch.allclose(soup["shadows"]["w"], torch.tensor([2.5, 4.5]))
    assert torch.allclose(soup["shadows"]["s"], torch.tensor(3.5))
    assert soup["step"] == 10


def test_shape_mismatch_raises(tmp_path):
    mod = _load()
    a = _write(tmp_path / "a.pt", {"w": torch.zeros(2)})
    b = _write(tmp_path / "b.pt", {"w": torch.zeros(3)})
    try:
        mod.build_soup([(a, 1.0), (b, 1.0)])
    except ValueError as exc:
        assert "shape mismatch" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")


def test_masks_kept_only_if_identical(tmp_path):
    mod = _load()
    mask = torch.tensor([0, 2], dtype=torch.long)
    a = _write(tmp_path / "a.pt", {"w": torch.ones(4)}, {"m": mask})
    b = _write(tmp_path / "b.pt", {"w": torch.ones(4)}, {"m": mask.clone()})
    same = mod.build_soup([(a, 1.0), (b, 1.0)])
    assert torch.equal(same["outlier_rows"]["m"], mask)
    c = _write(tmp_path / "c.pt", {"w": torch.ones(4)}, {"m": torch.tensor([1], dtype=torch.long)})
    diff = mod.build_soup([(a, 1.0), (c, 1.0)])
    assert diff["outlier_rows"] == {}


def test_weights_sum_must_be_positive(tmp_path):
    mod = _load()
    a = _write(tmp_path / "a.pt", {"w": torch.zeros(2)})
    try:
        mod.build_soup([(a, 0.0)])
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")
