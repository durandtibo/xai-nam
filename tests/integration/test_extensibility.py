r"""Test that a new term block or shape module works with the engine,
the losses, the penalties and the explanations without changing them."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from tests.helpers import as_table, make_generator
from xainam.data import Schema
from xainam.explain import feature_importance, shape_curves, shape_surfaces
from xainam.models import AdditiveModel, Block, FeatureTerms
from xainam.penalties import GroupLassoPenalty, OutputPenalty
from xainam.shapes import BaseShapeModule
from xainam.tasks import Regression
from xainam.training import prune_terms

if TYPE_CHECKING:
    from collections.abc import Sequence


class _Quadratic(BaseShapeModule):
    r"""A shape module with one quadratic function per term."""

    def __init__(self, num_terms: int) -> None:
        super().__init__(num_terms, 1, 1)
        self.weight = nn.Parameter(torch.zeros(num_terms, 2))

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        x = input[..., 0]
        return (self.weight[:, 0] * x + self.weight[:, 1] * x.square()).unsqueeze(-1)


class _Products(Block):
    r"""A block with a weighted product of the features of each term."""

    def __init__(self, terms: Sequence[Sequence[int]]) -> None:
        super().__init__(terms)
        self.weight = nn.Parameter(torch.zeros(len(self.terms)))

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        products = torch.stack([input[:, list(t)].prod(dim=1) for t in self.terms], dim=1)
        return (products * self.weight).unsqueeze(-1)

    def weights(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [(self.weight, torch.arange(len(self.terms)))]


def _data() -> tuple[torch.Tensor, torch.Tensor]:
    features = torch.rand(256, 2, generator=make_generator()) * 2 - 1
    return features, features[:, :1].square() + features[:, :1] * features[:, 1:]


def _trained_model() -> AdditiveModel:
    features, target = _data()
    model = AdditiveModel(
        Schema.numeric(2),
        [FeatureTerms([(0,), (1,)], _Quadratic(2)), _Products([(0, 1)])],
        Regression(),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    penalties = [GroupLassoPenalty(weight=1e-4), OutputPenalty(weight=1e-4)]
    for _ in range(200):
        optimizer.zero_grad()
        output = model(features)
        loss = nn.MSELoss()(output.outputs, target)
        for penalty in penalties:
            loss = loss + penalty(model, output.contributions)
        loss.backward()
        optimizer.step()
    return model.eval()


######################################
#     Tests for a custom block     #
######################################


def test_custom_block_is_trained() -> None:
    features, target = _data()
    assert nn.MSELoss()(_trained_model()(features).outputs, target) < 0.01


def test_custom_block_is_explained() -> None:
    features, _ = _data()
    model = _trained_model()
    assert feature_importance(model, as_table(model, features)).shape == (3, 1)
    assert len(shape_curves(model, as_table(model, features))) == 2
    assert len(shape_surfaces(model, as_table(model, features))) == 1


def test_custom_block_is_pruned() -> None:
    features, target = _data()
    model = _trained_model()
    prune_terms(model, as_table(model, features), as_table(model, features, target), tolerance=0.05)
    assert model.active_terms == (0, 2)
