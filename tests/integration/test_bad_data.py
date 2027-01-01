r"""Test that the functions that read data reject the values that they
cannot use."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from tests.helpers import as_table
from tests.integration.data_functions import (
    FUNCTIONS,
    fit_nothing,
    make_data,
    make_model,
    make_target,
)
from xainam.data import Schema
from xainam.explain import (
    LaplaceApproximation,
    pattern_gam,
)
from xainam.models import GPNAM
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
from xainam.training import fit, fit_ridge, prune_terms, train_gaminet

if TYPE_CHECKING:
    from collections.abc import Callable

    from xainam.tasks import Task

NAN = float("nan")
INF = float("inf")


##############################
#     Tests for features     #
##############################


# These functions take raw features without a schema, so a NaN is a missing value.
_NAN_IS_MISSING = {"sample_risk_sets", "interaction_strength", "MinMaxScaler.fit"}
_NAN_CHECKED = {k: v for k, v in FUNCTIONS.items() if k not in _NAN_IS_MISSING}


@pytest.mark.parametrize("function", _NAN_CHECKED.values(), ids=_NAN_CHECKED.keys())
def test_nan_feature_not_nullable(function: Callable[[torch.Tensor, str], object]) -> None:
    x = make_data()
    x[1, 0] = NAN
    with pytest.raises(ValueError, match=r"(is|are) not nullable"):
        function(x, "cpu")


@pytest.mark.parametrize("function", FUNCTIONS.values(), ids=FUNCTIONS.keys())
def test_infinite_feature(function: Callable[[torch.Tensor, str], object]) -> None:
    x = make_data()
    x[1, 0] = INF
    with pytest.raises(ValueError, match=r"infinite values"):
        function(x, "cpu")


@pytest.mark.parametrize("function", FUNCTIONS.values(), ids=FUNCTIONS.keys())
def test_integer_feature(function: Callable[[torch.Tensor, str], object]) -> None:
    x = torch.arange(16).reshape(8, 2) % 5
    with pytest.raises(TypeError, match=r"Expected floating point features"):
        function(x, "cpu")


#############################
#     Tests for targets     #
#############################


TASKS: dict[str, tuple[Task, torch.Tensor]] = {
    "Regression": (Regression(), torch.tensor([[NAN]])),
    "Binary": (Binary(), torch.tensor([[3.0]])),
    "Multiclass": (Multiclass(3), torch.tensor([[3.0]])),
    "Gaussian": (Gaussian(), torch.tensor([[INF]])),
    "InverseGamma": (InverseGamma(), torch.tensor([[0.0]])),
    "EvidentialRegression": (EvidentialRegression(), torch.tensor([[NAN]])),
    "EvidentialClassification": (EvidentialClassification(2), torch.tensor([[-1.0]])),
    "Cox": (Cox(), torch.tensor([[1.0, 2.0]])),
    "CoxTime": (CoxTime(), torch.tensor([[0.0, 2.0]])),
    "DiscreteTime": (DiscreteTime(), torch.tensor([[1.0, 0.5]])),
}


@pytest.mark.parametrize(("task", "target"), TASKS.values(), ids=TASKS.keys())
def test_target_out_of_domain(task: Task, target: torch.Tensor) -> None:
    with pytest.raises(ValueError, match=r"Expected"):
        task.validate_target(target)


@pytest.mark.parametrize(
    "function",
    [
        lambda y: fit(make_model("cpu"), as_table(make_model("cpu"), make_data(), y), max_epochs=1),
        lambda y: fit(
            make_model("cpu"),
            as_table(make_model("cpu"), make_data(), make_target()),
            val=as_table(make_model("cpu"), make_data(), y),
            max_epochs=1,
        ),
        lambda y: prune_terms(
            make_model("cpu"),
            as_table(make_model("cpu"), make_data()),
            as_table(make_model("cpu"), make_data(), y),
        ),
        lambda y: train_gaminet(
            lambda pairs: make_model("cpu", pairs=pairs),
            as_table(Schema.numeric(make_data().shape[1]), make_data(), y),
            as_table(Schema.numeric(make_data().shape[1]), make_data(), make_target()),
            fit=fit_nothing,
        ),
        lambda y: fit_ridge(
            GPNAM(Schema.numeric(2), Regression(), num_frequencies=4),
            as_table(GPNAM(Schema.numeric(2), Regression(), num_frequencies=4), make_data(), y),
        ),
        lambda y: LaplaceApproximation(make_model("cpu")).fit(
            as_table(Schema.numeric(2), make_data(), y)
        ),
        lambda y: pattern_gam(make_model("cpu"), as_table(make_model("cpu"), make_data(), y)),
    ],
    ids=[
        "fit",
        "fit-validation",
        "prune_terms",
        "train_gaminet",
        "fit_ridge",
        "laplace",
        "pattern",
    ],
)
def test_nan_target(function: Callable[[torch.Tensor], object]) -> None:
    target = make_target()
    target[1] = NAN
    with pytest.raises(ValueError, match=r"finite targets"):
        function(target)
