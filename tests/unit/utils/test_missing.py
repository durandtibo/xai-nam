from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.utils.tensor import get_available_devices

from xainam.utils.missing import compute_observed_range, validate_features

NAN = float("nan")
INF = float("inf")

DEVICES = get_available_devices()


############################################
#     Tests for compute_observed_range     #
############################################


def test_compute_observed_range() -> None:
    output = compute_observed_range(torch.tensor([[1.0, 5.0], [3.0, 2.0], [2.0, 8.0]]))
    assert objects_are_equal(output, (torch.tensor([1.0, 2.0]), torch.tensor([3.0, 8.0])))


def test_compute_observed_range_ignores_missing_values() -> None:
    output = compute_observed_range(torch.tensor([[NAN, 5.0], [3.0, NAN], [2.0, 8.0]]))
    assert objects_are_equal(output, (torch.tensor([2.0, 5.0]), torch.tensor([3.0, 8.0])))


def test_compute_observed_range_one_sample() -> None:
    output = compute_observed_range(torch.tensor([[1.0, 2.0]]))
    assert objects_are_equal(output, (torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0])))


def test_compute_observed_range_does_not_modify_input() -> None:
    features = torch.tensor([[NAN], [1.0]])
    compute_observed_range(features)
    assert objects_are_equal(features, torch.tensor([[NAN], [1.0]]), equal_nan=True)


def test_compute_observed_range_feature_without_observed_value() -> None:
    with pytest.raises(ValueError, match=r"The features \[1\] have no observed value"):
        compute_observed_range(torch.tensor([[1.0, NAN], [2.0, NAN]]))


@pytest.mark.parametrize("device", DEVICES)
def test_compute_observed_range_device(device: str) -> None:
    low, high = compute_observed_range(torch.ones(2, 1, device=device))
    assert low.device == torch.device(device)
    assert high.device == torch.device(device)


#######################################
#     Tests for validate_features     #
#######################################


@pytest.mark.parametrize("nullable", [None, (), (0,)])
def test_validate_features_complete(nullable: tuple[int, ...] | None) -> None:
    validate_features(torch.ones(3, 2), nullable=nullable)


def test_validate_features_nan_without_nullable_argument() -> None:
    validate_features(torch.full((3, 2), NAN))


def test_validate_features_nan_in_a_nullable_feature() -> None:
    validate_features(torch.tensor([[1.0, NAN]]), nullable=(1,))


def test_validate_features_nan_in_the_last_dimension() -> None:
    validate_features(torch.tensor([[[1.0, NAN]]]), nullable=(1,))


def test_validate_features_nan_in_a_feature_that_is_not_nullable() -> None:
    with pytest.raises(ValueError, match=r"The features \[0\] have NaN values"):
        validate_features(torch.tensor([[NAN, NAN]]), nullable=(1,))


@pytest.mark.parametrize("value", [INF, -INF])
def test_validate_features_infinite(value: float) -> None:
    with pytest.raises(ValueError, match=r"infinite values"):
        validate_features(torch.tensor([[value]]), nullable=(0,))


def test_validate_features_integer() -> None:
    with pytest.raises(TypeError, match=r"Expected floating point features"):
        validate_features(torch.zeros(2, 2, dtype=torch.long))
