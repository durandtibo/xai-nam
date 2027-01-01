r"""Train every model case with ``fit`` with its own task, and models
with each task.

``Ensemble`` is the exception: ``fit`` rejects it.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import pytest
import torch

from tests.helpers import as_table, make_codes, make_generator
from tests.registry import MODEL_CASES
from xainam.data import Schema, sample_risk_sets
from xainam.models import NAM, AdditiveModel, Ensemble
from xainam.tasks import (
    Binary,
    Cox,
    CoxTime,
    DiscreteTime,
    EvidentialClassification,
    EvidentialRegression,
    Gaussian,
    InverseGamma,
    Multiclass,
    Regression,
)
from xainam.training import fit

if TYPE_CHECKING:
    from tests.registry import ModuleCase
    from xainam.tasks import Task

_NUM_SAMPLES = 16


def _uniform(num_columns: int) -> torch.Tensor:
    return torch.rand(_NUM_SAMPLES, num_columns, generator=make_generator())


def _outcomes() -> torch.Tensor:
    times = torch.arange(1.0, _NUM_SAMPLES + 1) / _NUM_SAMPLES
    return torch.stack([times, torch.ones(_NUM_SAMPLES)], dim=1)


def _build(case: ModuleCase) -> AdditiveModel:
    model = case.build()
    assert isinstance(model, AdditiveModel)
    return model


def _target(task: Task) -> torch.Tensor:
    r"""Return targets that a task accepts.

    ``CoxTime`` has no target here: its rows and target are built from
    the features.
    """
    if isinstance(task, (Multiclass, EvidentialClassification)):
        return (torch.arange(_NUM_SAMPLES) % task.num_outputs).float()[:, None]
    if isinstance(task, (Cox, CoxTime, DiscreteTime)):
        return _outcomes()
    values = _uniform(task.target_width)
    if isinstance(task, Binary):
        return values.round()
    return values + 0.1


_TASKS = [
    Regression(),
    Regression(3),
    Binary(),
    Multiclass(3),
    Gaussian(),
    InverseGamma(),
    EvidentialRegression(),
    EvidentialClassification(3),
    Cox(),
    CoxTime(num_controls=3),
    DiscreteTime(num_eval_times=3),
]

_TRAINABLE_CASES = [case for case in MODEL_CASES if not isinstance(_build(case), Ensemble)]


def _fit_once(model: AdditiveModel, num_features: int) -> list[dict[str, float]]:
    r"""Train a model for one epoch on data that suit its task."""
    target = _target(model.task)
    features = torch.rand(_NUM_SAMPLES, num_features, generator=make_generator())
    if isinstance(model.task, CoxTime):
        # The last column of the rows is the time of the case.
        features, target = sample_risk_sets(
            features[:, :-1],
            target[:, 0],
            target[:, 1],
            num_controls=3,
            generator=make_generator(),
        )
    features = make_codes(model, features)
    # ``batch_size`` is not a multiple of the size of a group.
    return fit(model, as_table(model, features, target), max_epochs=1, batch_size=10)


@pytest.mark.parametrize("case", _TRAINABLE_CASES, ids=repr)
def test_fit_trains_every_model(case: ModuleCase) -> None:
    torch.manual_seed(0)
    history = _fit_once(_build(case), case.shape[1])
    assert torch.tensor(history[0]["train_loss"]).isfinite()


@pytest.mark.parametrize("task", _TASKS, ids=repr)
def test_fit_trains_with_every_task(task: Task) -> None:
    torch.manual_seed(0)
    history = _fit_once(NAM(Schema.numeric(3), copy.deepcopy(task), hidden_sizes=(4,)), 3)
    assert torch.tensor(history[0]["train_loss"]).isfinite()


@pytest.mark.parametrize("case", [c for c in MODEL_CASES if c not in _TRAINABLE_CASES], ids=repr)
def test_fit_rejects_an_ensemble(case: ModuleCase) -> None:
    features = torch.rand(_NUM_SAMPLES, case.shape[1], generator=make_generator())
    with pytest.raises(TypeError, match=r"fit does not train an Ensemble"):
        fit(_build(case), as_table(_build(case), features, _uniform(1)), max_epochs=1)
