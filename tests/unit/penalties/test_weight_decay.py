from __future__ import annotations

import torch
from coola.equality import objects_are_equal
from torch import nn

from xainam.penalties import WeightDecayPenalty


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.full((1,), 10.0))
        self.weight = nn.Parameter(torch.tensor([1.0, 2.0]))
        self.layer = nn.Module()
        self.layer.bias = nn.Parameter(torch.tensor([3.0]))


########################################
#     Tests for WeightDecayPenalty     #
########################################


def test_weight_decay_penalty_value() -> None:
    # (1 + 4 + 9) / (2 * 2 terms), the bias of the model is excluded.
    assert objects_are_equal(
        WeightDecayPenalty()(_Model(), torch.zeros(1, 2, 1)), torch.tensor(3.5)
    )


def test_weight_decay_penalty_ignores_frozen_parameters() -> None:
    model = _Model()
    model.weight.requires_grad_(False)
    assert objects_are_equal(WeightDecayPenalty()(model, torch.zeros(1, 2, 1)), torch.tensor(2.25))


def test_weight_decay_penalty_without_parameters() -> None:
    assert objects_are_equal(
        WeightDecayPenalty()(nn.Identity(), torch.zeros(1, 2, 1)), torch.tensor(0.0)
    )


def test_weight_decay_penalty_gradient() -> None:
    model = _Model()
    WeightDecayPenalty()(model, torch.zeros(1, 2, 1)).backward()
    assert objects_are_equal(model.weight.grad, torch.tensor([0.5, 1.0]))


def test_weight_decay_penalty_excludes_the_raw_intercept() -> None:
    model = _Model()
    model.raw_intercept = nn.Parameter(torch.tensor([10.0]))
    assert objects_are_equal(WeightDecayPenalty()(model, torch.zeros(1, 2, 1)), torch.tensor(3.5))
