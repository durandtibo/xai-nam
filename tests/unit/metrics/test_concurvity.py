from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import make_generator
from xainam.metrics import concurvity
from xainam.metrics.concurvity import mean_absolute_correlation

################################
#     Tests for concurvity     #
################################


def test_concurvity_identical_terms() -> None:
    x = torch.tensor([1.0, 2.0, 4.0])
    assert objects_are_allclose(
        concurvity(torch.stack([x, x], dim=1).unsqueeze(-1)), torch.tensor(1.0)
    )


def test_concurvity_uncorrelated_terms() -> None:
    x = torch.tensor([-1.0, 0.0, 1.0])
    assert objects_are_allclose(
        concurvity(torch.stack([x, x**2], dim=1).unsqueeze(-1)), torch.tensor(0.0)
    )


def test_concurvity_of_a_nan_term_is_nan() -> None:
    contributions = torch.tensor([[[1.0], [1.0]], [[float("nan")], [2.0]], [[3.0], [3.0]]])
    assert concurvity(contributions).isnan()


def test_concurvity_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected contributions of shape"):
        concurvity(torch.zeros(3, 2))


###############################################
#     Tests for mean_absolute_correlation     #
###############################################


def test_mean_absolute_correlation_matches_corrcoef() -> None:
    values = torch.rand(20, 3, 1, generator=make_generator(), dtype=torch.float64)
    matrix = torch.corrcoef(values[:, :, 0].T)
    expected = (matrix[0, 1].abs() + matrix[0, 2].abs() + matrix[1, 2].abs()) / 3
    assert objects_are_allclose(mean_absolute_correlation(values), expected)


@pytest.mark.parametrize("factor", [1.0, -2.0, 1e-30, 1e30])
def test_mean_absolute_correlation_of_proportional_terms(factor: float) -> None:
    x = torch.tensor([1.0, 2.0, 4.0])
    values = torch.stack([x, factor * x], dim=1).unsqueeze(-1)
    assert objects_are_allclose(mean_absolute_correlation(values), torch.tensor(1.0))


def test_mean_absolute_correlation_of_uncorrelated_terms() -> None:
    x = torch.tensor([-1.0, 0.0, 1.0])
    values = torch.stack([x, x**2], dim=1).unsqueeze(-1)
    assert objects_are_allclose(mean_absolute_correlation(values), torch.tensor(0.0))


def test_mean_absolute_correlation_of_independent_terms_is_small() -> None:
    values = torch.rand(10000, 2, 1, generator=make_generator())
    assert mean_absolute_correlation(values) < 0.05


def test_mean_absolute_correlation_averages_the_outputs() -> None:
    x = torch.tensor([-1.0, 0.0, 1.0])
    correlated = torch.stack([x, x], dim=1)
    uncorrelated = torch.stack([x, x**2], dim=1)
    values = torch.stack([correlated, uncorrelated], dim=2)
    assert objects_are_allclose(mean_absolute_correlation(values), torch.tensor(0.5))


def test_mean_absolute_correlation_constant_term() -> None:
    values = torch.tensor([[[0.1], [1.0]], [[0.1], [2.0]], [[0.1], [3.0]]])
    assert objects_are_equal(mean_absolute_correlation(values), torch.tensor(0.0))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_mean_absolute_correlation_of_a_non_finite_term_is_nan(value: float) -> None:
    values = torch.tensor([[[1.0], [1.0]], [[value], [2.0]], [[3.0], [3.0]]])
    assert mean_absolute_correlation(values).isnan()


@pytest.mark.parametrize("shape", [(1, 3, 1), (0, 3, 1), (5, 1, 1), (5, 0, 1)])
def test_mean_absolute_correlation_not_enough_values(shape: tuple[int, ...]) -> None:
    assert objects_are_equal(mean_absolute_correlation(torch.ones(shape)), torch.tensor(0.0))


def test_mean_absolute_correlation_gradient_with_constant_term_is_finite() -> None:
    values = torch.tensor(
        [[[0.0], [1.0], [1.0]], [[0.0], [2.0], [3.0]], [[0.0], [3.0], [2.0]]], requires_grad=True
    )
    mean_absolute_correlation(values).backward()
    assert values.grad is not None
    assert torch.isfinite(values.grad).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mean_absolute_correlation_low_precision(dtype: torch.dtype) -> None:
    x = torch.tensor([1.0, 2.0, 3.0], dtype=dtype)
    output = mean_absolute_correlation(torch.stack([x, x], dim=1).unsqueeze(-1))
    assert output.dtype == torch.float32
    assert objects_are_allclose(output, torch.tensor(1.0))


@pytest.mark.parametrize("device", get_available_devices())
def test_mean_absolute_correlation_device(device: str) -> None:
    values = torch.rand(5, 3, 2, generator=make_generator()).to(device)
    output = mean_absolute_correlation(values)
    assert output.shape == ()
    assert output.device == values.device


def test_mean_absolute_correlation_does_not_mutate_the_input() -> None:
    values = torch.tensor([[[1.0], [2.0]], [[3.0], [5.0]]])
    mean_absolute_correlation(values)
    assert objects_are_equal(values, torch.tensor([[[1.0], [2.0]], [[3.0], [5.0]]]))


def test_mean_absolute_correlation_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected contributions of shape"):
        mean_absolute_correlation(torch.zeros(3, 2))
