"""Tests for streaming-state distillation (docs/streaming_state_distillation_design.md).

The seven required properties:
  1. temporal alignment: student/teacher positions are compared one-to-one
  2. chunk-mask correctness: only real-label positions contribute
  3. padding invariance: masked padding cannot change the loss
  4. no future information: positions beyond the mask never contribute
  5. gradient flow only through the student
  6. teacher parameters are frozen (hook capture does not mutate them)
  7. lambda=0 reproduces the baseline loss exactly

Plus the forward-hook capture and the warmup schedule.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from asr1bit.train.qat import (
    LayerStateTap,
    state_distill_lambda,
    state_distillation_loss,
)


def _labels(*values: int) -> torch.Tensor:
    return torch.tensor([list(values)], dtype=torch.long)


def test_temporal_alignment_is_positionwise() -> None:
    states = torch.randn(1, 5, 8)
    labels = _labels(1, 1, 1, 1, 1)
    assert state_distillation_loss(states, states, labels).item() == 0.0

    swapped = states.clone()
    swapped[:, 2] = states[:, 3]
    swapped[:, 3] = states[:, 2]
    assert state_distillation_loss(states, swapped, labels).item() > 0.0


def test_negative_mask_ignores_prompt_positions() -> None:
    student = torch.randn(1, 6, 4)
    teacher = torch.randn(1, 6, 4)
    labels = _labels(-100, -100, 1, 1, 1, -100)
    base = state_distillation_loss(student, teacher, labels)

    perturbed_student = student.clone()
    perturbed_teacher = teacher.clone()
    perturbed_student[:, 0] += 100.0
    perturbed_student[:, 5] -= 50.0
    perturbed_teacher[:, 0] -= 100.0
    assert torch.equal(
        state_distillation_loss(perturbed_student, perturbed_teacher, labels), base
    )

    perturbed_student = student.clone()
    perturbed_student[:, 2] += 100.0
    assert not torch.equal(
        state_distillation_loss(perturbed_student, teacher, labels), base
    )


def test_padding_invariance() -> None:
    student = torch.randn(1, 4, 6)
    teacher = torch.randn(1, 4, 6)
    labels = _labels(1, 1, 1, 1)
    base = state_distillation_loss(student, teacher, labels)

    padded_student = torch.cat([student, torch.randn(1, 3, 6)], dim=1)
    padded_teacher = torch.cat([teacher, torch.randn(1, 3, 6)], dim=1)
    padded_labels = torch.cat([labels, _labels(-100, -100, -100)], dim=1)
    assert torch.allclose(
        state_distillation_loss(padded_student, padded_teacher, padded_labels),
        base,
        atol=1e-7,
    )


def test_no_future_information() -> None:
    student = torch.randn(1, 5, 4)
    teacher = torch.randn(1, 5, 4)
    labels = _labels(1, 1, 1, -100, -100)
    base = state_distillation_loss(student, teacher, labels)

    future_perturbed = student.clone()
    future_perturbed[:, 3:] = torch.randn(1, 2, 4)
    assert torch.allclose(
        state_distillation_loss(future_perturbed, teacher, labels), base, atol=1e-7
    )


def test_gradients_flow_only_through_student() -> None:
    # The trainer computes the teacher under no_grad / with frozen parameters.
    student = torch.randn(1, 4, 8, requires_grad=True)
    teacher = torch.randn(1, 4, 8)
    labels = _labels(1, 1, 1, 1)
    state_distillation_loss(student, teacher, labels).backward()

    assert student.grad is not None and student.grad.abs().sum().item() > 0.0
    assert teacher.grad is None


def test_tap_captures_output_and_leaves_parameters_untouched() -> None:
    model = nn.Sequential(nn.Linear(4, 6), nn.Tanh(), nn.Linear(6, 2))
    tap = LayerStateTap(model[0])
    before = {name: value.clone() for name, value in model.state_dict().items()}

    x = torch.randn(3, 4)
    with torch.no_grad():
        model(x)

    assert tap.value is not None
    assert tap.value.shape == (3, 6)
    assert torch.allclose(tap.value, model[0](x))
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])

    tap.clear()
    assert tap.value is None
    tap.close()


def test_tuple_layer_output_is_unwrapped() -> None:
    class TupleLayer(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
            return (x * 2.0,)

    layer = TupleLayer()
    tap = LayerStateTap(layer)
    x = torch.randn(2, 3)
    layer(x)
    assert torch.allclose(tap.value, x * 2.0)
    tap.close()


def test_lambda_zero_is_exactly_baseline() -> None:
    ce = torch.tensor(1.2345)
    state = torch.tensor(9.0)
    lam = state_distill_lambda(step=0, weight=0.0, warmup_steps=200)
    assert lam == 0.0
    assert torch.equal(ce + lam * state, ce)


def test_lambda_warmup_ramps_and_caps() -> None:
    assert state_distill_lambda(0, 0.1, 10) == pytest.approx(0.01)
    assert state_distill_lambda(4, 0.1, 10) == pytest.approx(0.05)
    assert state_distill_lambda(9, 0.1, 10) == pytest.approx(0.1)
    assert state_distill_lambda(100, 0.1, 10) == pytest.approx(0.1)
    assert state_distill_lambda(0, 0.1, 0) == pytest.approx(0.1)
