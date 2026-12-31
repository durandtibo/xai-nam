from __future__ import annotations

import pytest
import torch

from xainam.utils.validation import (
    validate_class_indices,
    validate_feature_names,
    validate_feature_shape,
    validate_index,
    validate_initialization_data,
    validate_input_shape,
    validate_positive_int,
    validate_prediction_shape,
    validate_probability,
    validate_single_output,
    validate_target_shape,
)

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


##########################################
#     Tests for validate_probability     #
##########################################


@pytest.mark.parametrize("value", [0.0, 0.5, 0.999])
def test_validate_probability_valid(value: float) -> None:
    assert validate_probability(value, name="x") is None


@pytest.mark.parametrize("value", [-0.1, 1.0, 2.0])
def test_validate_probability_invalid(value: float) -> None:
    with pytest.raises(ValueError, match=r"x"):
        validate_probability(value, name="x")


#######################################
#     Tests for validate_feature_shape     #
#######################################


@pytest.mark.parametrize("shape", [(0, 3), (1, 3), (5, 3)])
def test_validate_features_valid(shape: tuple[int, ...]) -> None:
    assert validate_feature_shape(torch.zeros(shape), 3) is None


@pytest.mark.parametrize("shape", [(3,), (5, 2), (5, 3, 1), ()])
def test_validate_features_invalid_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"Expected an input of shape \(batch_size, 3\)"):
        validate_feature_shape(torch.zeros(shape), 3)


@pytest.mark.parametrize("num_samples", [2, 3])
def test_validate_features_enough_samples(num_samples: int) -> None:
    assert validate_feature_shape(torch.zeros(num_samples, 3), 3, min_samples=2) is None


def test_validate_features_not_enough_samples() -> None:
    with pytest.raises(ValueError, match=r"Expected features of shape \(num_samples >= 2, 3\)"):
        validate_feature_shape(torch.zeros(1, 3), 3, min_samples=2)


####################################
#     Tests for validate_index     #
####################################


@pytest.mark.parametrize("index", [0, 2])
def test_validate_index_valid(index: int) -> None:
    assert validate_index(index, 3, name="feature index") is None


@pytest.mark.parametrize("index", [-1, 3])
def test_validate_index_out_of_range(index: int) -> None:
    with pytest.raises(ValueError, match=r"feature index"):
        validate_index(index, 3, name="feature index")


def test_validate_index_not_an_integer() -> None:
    with pytest.raises(TypeError, match=r"feature index"):
        validate_index(1.0, 3, name="feature index")


###############################################
#     Tests for validate_prediction_shape     #
###############################################


def test_validate_prediction_shape() -> None:
    assert validate_prediction_shape(torch.zeros(3, 2), 2) is None


@pytest.mark.parametrize("shape", [(2,), (3, 1), (3, 2, 1)])
def test_validate_prediction_shape_invalid(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"Expected a prediction of shape \(batch_size, 2\)"):
        validate_prediction_shape(torch.zeros(shape), 2)


###########################################
#     Tests for validate_target_shape     #
###########################################


def test_validate_target_shape() -> None:
    assert validate_target_shape(torch.zeros(3, 1), (3, 1)) is None


@pytest.mark.parametrize("shape", [(3,), (2, 1), (3, 2)])
def test_validate_target_shape_invalid(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"Expected a target of shape \(3, 1\)"):
        validate_target_shape(torch.zeros(shape), (3, 1))


##################################################
#     Tests for validate_initialization_data     #
##################################################


def test_validate_initialization_data() -> None:
    data = torch.tensor([[[0.0], [float("nan")]], [[1.0], [2.0]]])
    assert validate_initialization_data(data, (2, 1)) is None


@pytest.mark.parametrize(
    "data",
    [torch.zeros(3, 2), torch.zeros(0, 2, 1), torch.full((3, 2, 1), float("nan"))],
    ids=["ndim", "no-sample", "not-observed"],
)
def test_validate_initialization_data_invalid(data: torch.Tensor) -> None:
    with pytest.raises(ValueError, match=r"Expected .*shape"):
        validate_initialization_data(data, (2, 1))


@pytest.mark.parametrize("value", [float("inf"), float("-inf")])
def test_validate_initialization_data_infinite(value: float) -> None:
    with pytest.raises(ValueError, match=r"received infinite values"):
        validate_initialization_data(torch.full((3, 2, 1), value), (2, 1))


############################################
#     Tests for validate_feature_names     #
############################################


@pytest.mark.parametrize("names", [None, ("a", "b")])
def test_validate_feature_names(names: tuple[str, ...] | None) -> None:
    validate_feature_names(names, 2)


@pytest.mark.parametrize("names", [(), ("a",), ("a", "b", "c")])
def test_validate_feature_names_wrong_number(names: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match=r"Expected 2 feature names but received"):
        validate_feature_names(names, 2)


############################################
#     Tests for validate_single_output     #
############################################


def test_validate_single_output() -> None:
    validate_single_output(1, name="NAM")


@pytest.mark.parametrize("num_outputs", [0, 2])
def test_validate_single_output_wrong_number(num_outputs: int) -> None:
    with pytest.raises(TypeError, match=r"NAM has \d outputs but a model with one output"):
        validate_single_output(num_outputs, name="NAM")


############################################
#     Tests for validate_class_indices     #
############################################


@pytest.mark.parametrize("values", [[], [0], [0, 2], [1.0, 2.0]])
def test_validate_class_indices(values: list) -> None:
    validate_class_indices(torch.tensor(values), 3)


@pytest.mark.parametrize("value", [-1.0, 3.0, 0.5, float("nan")])
def test_validate_class_indices_incorrect(value: float) -> None:
    with pytest.raises(ValueError, match=r"Expected class indices in \[0, 3\)"):
        validate_class_indices(torch.tensor([value]), 3)
