from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from torch import nn

from tests.helpers import (
    ComputedModel,
    as_table,
    make_generator,
    make_missing_data,
    make_missing_model,
)
from xainam.data import Schema
from xainam.explain import PatternGAM, pattern_gam
from xainam.explain.pattern import _fit_logistic
from xainam.models import NAM
from xainam.tasks import Binary, Gaussian, Multiclass, Regression, Task

if TYPE_CHECKING:
    from xainam.models import AdditiveModel


class LinearModel(ComputedModel):
    r"""A linear model with given weights."""

    def __init__(
        self, weights: list[float], num_outputs: int = 1, *, task: Task | None = None
    ) -> None:
        super().__init__(len(weights), [(i,) for i in range(len(weights))], num_outputs)
        if task is not None:
            self.task = task
        self.coefficients = nn.Parameter(torch.tensor(weights))

    def _compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return (input * self.coefficients).unsqueeze(-1).expand(-1, -1, self.num_outputs)


def _suppressor() -> tuple[AdditiveModel, torch.Tensor, torch.Tensor]:
    r"""The first feature is the signal plus a noise that the second
    feature measures: the model x1 - x2 recovers the signal."""
    generator = make_generator()
    signal = torch.randn(20000, generator=generator)
    noise = torch.randn(20000, generator=generator)
    data = torch.stack([signal + noise, noise], dim=1)
    model = LinearModel([1.0, -1.0])
    return model, data, signal.unsqueeze(1)


#################################
#     Tests for pattern_gam     #
#################################


def test_pattern_gam_suppressor_is_used_by_the_model() -> None:
    model, data, targets = _suppressor()
    assert objects_are_allclose(
        pattern_gam(model, as_table(model, data, targets)).model_std,
        torch.tensor([1.414, 1.0]),
        atol=0.02,
    )


def test_pattern_gam_suppressor_has_no_pattern() -> None:
    model, data, targets = _suppressor()
    # Cov[(x1 / sqrt(2), -x2), signal] = (1 / sqrt(2), 0)
    assert objects_are_allclose(
        pattern_gam(model, as_table(model, data, targets)).pattern,
        torch.tensor([0.707, 0.0]),
        atol=0.02,
    )


def test_pattern_gam_suppressor_has_no_pattern_shape_function() -> None:
    model, data, targets = _suppressor()
    assert objects_are_allclose(
        pattern_gam(model, as_table(model, data, targets)).pattern_std,
        torch.tensor([0.707, 0.0]),
        atol=0.02,
    )


def test_pattern_gam_regression_equals_the_least_squares() -> None:
    model = LinearModel([2.0])
    data = torch.tensor([[0.0], [1.0], [2.0]])
    explanation = pattern_gam(model, as_table(model, data, torch.tensor([[1.0], [2.0], [6.0]])))
    # The contributions are -2, 0 and 2: the least squares line is 1.25 z + 3.
    assert objects_are_allclose(explanation.slope, torch.tensor([1.25]))
    assert objects_are_allclose(explanation.intercept, torch.tensor([3.0]))


def test_pattern_gam_classification_equals_logistic_regression() -> None:
    model = LinearModel([1.0], task=Binary())
    # Two values of the feature, with 1 and 3 positives out of 4 samples.
    data = torch.tensor([[0.0]] * 4 + [[2.0]] * 4)
    targets = torch.tensor([1.0, 0, 0, 0, 1, 1, 1, 0]).unsqueeze(1)
    explanation = pattern_gam(model, as_table(model, data, targets))
    # The logits are -log(3) and log(3) at the contributions -1 and 1.
    assert objects_are_allclose(explanation.slope, torch.tensor([1.0986123]), atol=1e-4)
    assert objects_are_allclose(explanation.intercept, torch.tensor([0.0]), atol=1e-4)


def test_pattern_gam_constant_term() -> None:
    model = LinearModel([1.0, 0.0])
    data = torch.rand(10, 2, generator=make_generator())
    explanation = pattern_gam(model, as_table(model, data, data[:, :1]))
    assert explanation.pattern[1].item() == 0.0
    assert explanation.slope[1].item() == 0.0


def test_pattern_gam_keeps_the_training_mode() -> None:
    model, data, targets = _suppressor()
    pattern_gam(model, as_table(model, data, targets))
    assert model.training


@pytest.mark.parametrize("task", [Multiclass(2), Gaussian()], ids=repr)
def test_pattern_gam_unsupported_task(task: Task) -> None:
    model = NAM(Schema.numeric(2), task, hidden_sizes=(4,))
    with pytest.raises(TypeError, match=r"model\.task"):
        pattern_gam(model, as_table(model, torch.zeros(4, 2), torch.zeros(4, 1)))


def test_pattern_gam_target_not_valid_for_the_task() -> None:
    model = LinearModel([1.0, -1.0], task=Binary())
    _, data, targets = _suppressor()
    with pytest.raises(ValueError, match=r"Expected targets in \[0, 1\]"):
        pattern_gam(model, as_table(model, data, targets))


def test_pattern_gam_invalid_targets() -> None:
    model, data, targets = _suppressor()
    with pytest.raises(ValueError, match=r"target.ndim"):
        pattern_gam(model, as_table(model, data, targets[:, 0]))


def test_pattern_gam_several_outputs() -> None:
    model = LinearModel([1.0], num_outputs=2)
    with pytest.raises(TypeError, match=r"LinearModel has 2 outputs"):
        pattern_gam(model, as_table(model, torch.ones(4, 1), torch.zeros(4, 1)))


################################
#     Tests for PatternGAM     #
################################


def _explanation() -> PatternGAM:
    return PatternGAM(
        pattern=torch.tensor([0.5, 0.0]),
        slope=torch.tensor([2.0, 0.0]),
        intercept=torch.tensor([1.0, -1.0]),
        model_std=torch.tensor([3.0, 4.0]),
        pattern_std=torch.tensor([6.0, 0.0]),
    )


def test_pattern_gam_importance() -> None:
    assert objects_are_equal(_explanation().importance, torch.tensor([18.0, 0.0]))


def test_pattern_gam_transform() -> None:
    contributions = torch.tensor([[[1.0], [5.0]]])
    assert objects_are_equal(
        _explanation().transform(contributions), torch.tensor([[[3.0], [-1.0]]])
    )


@pytest.mark.parametrize("shape", [(2,), (4, 3, 1), (4, 2, 2), (4, 2)])
def test_pattern_gam_transform_invalid_shape(shape: tuple) -> None:
    with pytest.raises(ValueError, match=r"Expected contributions of shape"):
        _explanation().transform(torch.zeros(shape))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_pattern_gam_keeps_the_dtype_of_the_model(dtype: torch.dtype) -> None:
    model, data, targets = _suppressor()
    explanation = pattern_gam(
        model.to(dtype), as_table(model.to(dtype), data.to(dtype), targets.to(dtype))
    )
    assert explanation.pattern.dtype == dtype
    assert explanation.slope.dtype == dtype
    assert explanation.importance.dtype == dtype


###################################
#     Tests for _fit_logistic     #
###################################


def test_fit_logistic_columns_are_independent() -> None:
    features = torch.tensor([[-1.0, 1.0]] * 4 + [[1.0, -1.0]] * 4, dtype=torch.double)
    targets = torch.tensor([1.0, 0, 0, 0, 1, 1, 1, 0], dtype=torch.double)
    slopes, intercepts = _fit_logistic(
        features, targets, torch.full((8,), 0.125, dtype=torch.double)
    )
    assert objects_are_allclose(
        slopes, torch.tensor([1.0986123, -1.0986123], dtype=torch.double), atol=1e-4
    )
    assert objects_are_allclose(intercepts, torch.zeros(2, dtype=torch.double), atol=1e-4)


########################################
#     Tests for the missing values     #
########################################


def test_pattern_gam_with_missing_values() -> None:
    model = make_missing_model()
    x, _ = make_missing_data()
    explanation = pattern_gam(model, as_table(model, x, torch.ones(8, 1)))
    assert torch.isfinite(explanation.model_std).all()


##################################
#     Tests for the weights      #
##################################


@pytest.mark.parametrize("task", [Regression(), Binary()], ids=["regression", "binary"])
def test_pattern_gam_weight_two_is_the_row_twice(task: Task) -> None:
    model = LinearModel([1.0, -1.0], task=task)
    _, data, targets = _suppressor()
    targets = (targets > 0).float()
    weight = torch.ones(len(data))
    weight[0] = 2.0
    rows = torch.cat([torch.arange(len(data)), torch.tensor([0])])
    weighted = pattern_gam(model, as_table(model, data, targets, weight))
    repeated = pattern_gam(model, as_table(model, data[rows], targets[rows]))
    assert objects_are_allclose(weighted.slope, repeated.slope, atol=1e-4)


def test_pattern_gam_two_target_columns() -> None:
    model, data, targets = _suppressor()
    with pytest.raises(ValueError, match=r"Expected targets of shape"):
        pattern_gam(model, as_table(model, data, targets.repeat(1, 2)))
