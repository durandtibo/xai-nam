r"""Test that everything but ``forward`` and ``fit`` ignores the mode of
the model and records no gradient."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_equal

from tests.helpers import as_table, categorical_schema
from tests.registry import MODEL_CASES, ModuleCase
from xainam.data import Schema
from xainam.explain import local_contributions, shape_curves
from xainam.models import NATT, AdditiveModel, BayesNAM, Ensemble
from xainam.tasks import Regression

if TYPE_CHECKING:
    from collections.abc import Callable


def _compute_contributions(model: AdditiveModel, x: torch.Tensor) -> torch.Tensor:
    return model.compute_contributions(as_table(model, x))


def _predict(model: AdditiveModel, x: torch.Tensor) -> torch.Tensor:
    return model.predict(as_table(model, x))


def _compute_mean_contributions(model: AdditiveModel, x: torch.Tensor) -> torch.Tensor:
    return model.compute_mean_contributions(as_table(model, x))


def _local_contributions(model: AdditiveModel, x: torch.Tensor) -> torch.Tensor:
    return local_contributions(model, as_table(model, x), as_table(model, x)).contributions


def _shape_curves(model: AdditiveModel, x: torch.Tensor) -> list[torch.Tensor]:
    return [curve.y for curve in shape_curves(model, as_table(model, x), num_points=3)]


TOOLS = [
    _compute_contributions,
    _predict,
    _compute_mean_contributions,
    _local_contributions,
    _shape_curves,
]


def _build(case: ModuleCase) -> AdditiveModel:
    torch.manual_seed(0)
    model = case.build()
    assert isinstance(model, AdditiveModel)
    return model


def _check_pure(model: AdditiveModel, evaluate: Callable[[], object]) -> None:
    model.eval()
    expected = evaluate()
    model.train()
    assert objects_are_equal(evaluate(), expected)


##########################################
#     Tests for the pure evaluation      #
##########################################


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_tool_ignores_the_training_mode(case: ModuleCase, tool: Callable) -> None:
    model = _build(case)
    x = case.make_input()
    _check_pure(model, lambda: tool(model, x))


@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_predict_records_no_gradient(case: ModuleCase) -> None:
    assert not _build(case).predict(as_table(_build(case), case.make_input())).requires_grad


def test_member_contributions_is_pure() -> None:
    torch.manual_seed(0)
    ensemble = Ensemble(
        [
            BayesNAM(Schema.numeric(3), Regression(), hidden_sizes=(8,), dropout=0.5)
            for _ in range(2)
        ]
    )
    x = torch.rand(5, 3, generator=torch.Generator().manual_seed(0))
    _check_pure(ensemble, lambda: ensemble.member_contributions(x))
    assert not ensemble.member_contributions(x).requires_grad


def test_sample_contributions_is_pure() -> None:
    torch.manual_seed(0)
    model = BayesNAM(Schema.numeric(3), Regression(), hidden_sizes=(8,), dropout=0.5)
    x = torch.rand(5, 3, generator=torch.Generator().manual_seed(0))
    _check_pure(
        model,
        lambda: model.sample_contributions(x, 2, generator=torch.Generator().manual_seed(1)),
    )
    assert not model.sample_contributions(x, 2).requires_grad


def test_compute_attention_is_pure() -> None:
    torch.manual_seed(0)
    model = NATT(
        categorical_schema(3, {0: 2, 2: 3}),
        Regression(),
        attention_dropout=0.5,
        ff_dropout=0.5,
    )
    x = torch.tensor([[0.0, 0.5, 0.0], [1.0, 0.5, 2.0]])
    _check_pure(model, lambda: model.compute_attention(x))
    assert not model.compute_attention(x)[0].requires_grad
