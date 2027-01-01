from __future__ import annotations

import torch
from coola.equality import objects_are_equal
from torch import nn

from xainam.data import Schema
from xainam.models import NAM, Ensemble
from xainam.penalties import WeightDecayPenalty
from xainam.tasks import Regression


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.full((1,), 10.0))
        self.weight = nn.Parameter(torch.tensor([1.0, 2.0]))
        self.layer = nn.Module()
        self.layer.bias = nn.Parameter(torch.tensor([3.0]))

    def structural_parameters(self) -> list[nn.Parameter]:
        return [self.bias]


########################################
#     Tests for WeightDecayPenalty     #
########################################


def test_weight_decay_penalty_value() -> None:
    # (1 + 4 + 9) / (2 * 2 terms), the structural parameter is excluded.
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


def test_weight_decay_penalty_excludes_intercepts_of_ensemble_members() -> None:
    model = Ensemble([NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)) for _ in range(2)])
    WeightDecayPenalty()(model, torch.zeros(1, 2, 1)).backward()
    assert model.members[0].bias.grad is None


def test_weight_decay_penalty_excludes_declared_parameters_of_submodules() -> None:
    model = nn.Sequential(_Model())
    # Same value as for the model itself: the declaration of a submodule is used.
    assert objects_are_equal(WeightDecayPenalty()(model, torch.zeros(1, 2, 1)), torch.tensor(3.5))
