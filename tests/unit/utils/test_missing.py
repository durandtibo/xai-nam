from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from xainam.utils.missing import (
    apply_missing_mask,
    compute_observed_range,
    validate_missing_mask,
    validate_missing_shape,
)

############################################
#     Tests for compute_observed_range     #
############################################


def test_compute_observed_range_ignores_nan() -> None:
    data = torch.tensor([[1.0, torch.nan], [torch.nan, 5.0], [3.0, -5.0]])
    low, high = compute_observed_range(data)
    assert objects_are_equal(low, torch.tensor([1.0, -5.0]))
    assert objects_are_equal(high, torch.tensor([3.0, 5.0]))


def test_compute_observed_range_feature_without_value() -> None:
    with pytest.raises(ValueError, match=r"The features \[1\] have no observed value"):
        compute_observed_range(torch.tensor([[1.0, torch.nan]]))


###########################################
#     Tests for validate_missing_mask     #
###########################################

NAN = float("nan")


def test_validate_missing_mask_without_mask() -> None:
    assert validate_missing_mask(torch.ones(2, 3), None) is None


def test_validate_missing_mask_with_mask() -> None:
    features = torch.tensor([[1.0, NAN], [NAN, 2.0]])
    missing = torch.tensor([[False, True], [True, False]])
    assert validate_missing_mask(features, missing) is None


def test_validate_missing_mask_all_false() -> None:
    assert validate_missing_mask(torch.ones(2, 3), torch.zeros(2, 3, dtype=torch.bool)) is None


def test_validate_missing_mask_empty() -> None:
    assert validate_missing_mask(torch.ones(0, 3), torch.zeros(0, 3, dtype=torch.bool)) is None


def test_validate_missing_mask_nan_without_mask() -> None:
    with pytest.raises(ValueError, match=r"NaN values but no mask"):
        validate_missing_mask(torch.tensor([[NAN]]), None)


def test_validate_missing_mask_nan_not_masked() -> None:
    with pytest.raises(ValueError, match=r"not marked as missing"):
        validate_missing_mask(torch.tensor([[NAN]]), torch.tensor([[False]]))


def test_validate_missing_mask_masked_value_not_nan() -> None:
    with pytest.raises(ValueError, match=r"must be NaN where the mask"):
        validate_missing_mask(torch.tensor([[1.0]]), torch.tensor([[True]]))


@pytest.mark.parametrize("shape", [(2,), (2, 2), (3, 3)])
def test_validate_missing_mask_incorrect_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"missing.shape"):
        validate_missing_mask(torch.ones(2, 3), torch.zeros(shape, dtype=torch.bool))


@pytest.mark.parametrize("dtype", [torch.float32, torch.uint8, torch.int64])
def test_validate_missing_mask_incorrect_dtype(dtype: torch.dtype) -> None:
    with pytest.raises(ValueError, match=r"missing.dtype"):
        validate_missing_mask(torch.ones(2, 3), torch.zeros(2, 3, dtype=dtype))


############################################
#     Tests for validate_missing_shape     #
############################################


def test_validate_missing_shape() -> None:
    assert validate_missing_shape(torch.ones(2, 3), torch.ones(2, 3, dtype=torch.bool)) is None


def test_validate_missing_shape_incorrect_shape() -> None:
    with pytest.raises(ValueError, match=r"missing.shape"):
        validate_missing_shape(torch.ones(2, 3), torch.ones(2, 2, dtype=torch.bool))


def test_validate_missing_shape_incorrect_dtype() -> None:
    with pytest.raises(ValueError, match=r"missing.dtype"):
        validate_missing_shape(torch.ones(2, 3), torch.ones(2, 3))


########################################
#     Tests for apply_missing_mask     #
########################################


def test_apply_missing_mask() -> None:
    output = apply_missing_mask(
        torch.tensor([[1.0, 2.0], [3.0, NAN]]), torch.tensor([[True, False], [False, False]])
    )
    assert objects_are_equal(output, torch.tensor([[NAN, 2.0], [3.0, NAN]]), equal_nan=True)


def test_apply_missing_mask_dtype() -> None:
    output = apply_missing_mask(
        torch.ones(2, dtype=torch.float64), torch.zeros(2, dtype=torch.bool)
    )
    assert output.dtype == torch.float64


def test_apply_missing_mask_does_not_modify_input() -> None:
    features = torch.ones(2)
    apply_missing_mask(features, torch.ones(2, dtype=torch.bool))
    assert objects_are_equal(features, torch.ones(2))


def test_apply_missing_mask_incorrect_shape() -> None:
    with pytest.raises(ValueError, match=r"missing.shape"):
        apply_missing_mask(torch.ones(2), torch.ones(3, dtype=torch.bool))
