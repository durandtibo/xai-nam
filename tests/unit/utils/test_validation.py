from __future__ import annotations

import pytest
import torch

from xainam.utils.validation import validate_input_shape, validate_positive_int

###########################################
#     Tests for validate_positive_int     #
###########################################


@pytest.mark.parametrize("value", [1, 2, 100])
def test_validate_positive_int_valid(value: int) -> None:
    assert validate_positive_int(value, name="x") is None


@pytest.mark.parametrize("value", [0, -1])
def test_validate_positive_int_too_small(value: int) -> None:
    with pytest.raises(ValueError, match=r"x"):
        validate_positive_int(value, name="x")


@pytest.mark.parametrize("value", [1.0, "1", None])
def test_validate_positive_int_not_an_int(value: object) -> None:
    with pytest.raises(TypeError, match=r"x"):
        validate_positive_int(value, name="x")


##########################################
#     Tests for validate_input_shape     #
##########################################


@pytest.mark.parametrize("shape", [(3, 4), (2, 3, 4), (5, 2, 3, 4)])
def test_validate_input_shape_valid(shape: tuple[int, ...]) -> None:
    assert validate_input_shape(torch.zeros(shape), (3, 4)) is None


@pytest.mark.parametrize("shape", [(4,), (3, 5), (2, 4, 4), ()])
def test_validate_input_shape_invalid(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"Expected an input of shape \(\*, 3, 4\)"):
        validate_input_shape(torch.zeros(shape), (3, 4))
