r"""Contain functions to validate arguments and inputs."""

from __future__ import annotations

__all__ = [
    "validate_class_indices",
    "validate_feature_names",
    "validate_feature_shape",
    "validate_index",
    "validate_initialization_data",
    "validate_input_shape",
    "validate_positive_int",
    "validate_prediction_shape",
    "validate_probability",
    "validate_single_output",
    "validate_target_shape",
]

from typing import TYPE_CHECKING, Any

import torch
from coola.validation import validate_ge, validate_int, validate_lt

if TYPE_CHECKING:
    from collections.abc import Sequence


def validate_positive_int(value: Any, *, name: str) -> None:
    r"""Validate that a value is an integer greater than or equal to 1.

    Args:
        value: The value to validate.
        name: The name of the argument, used in the error messages.

    Raises:
        TypeError: if ``value`` is not an integer.
        ValueError: if ``value`` is lower than 1.

    Example:
        ```pycon
        >>> from xainam.utils.validation import validate_positive_int
        >>> validate_positive_int(3, name="num_features")

        ```
    """
    validate_int(value, name=name)
    validate_ge(value, 1, name=name)


def validate_feature_names(feature_names: Sequence[str] | None, num_features: int) -> None:
    r"""Validate the optional names of the features of a model.

    Args:
        feature_names: The names, or ``None``.
        num_features: The number of features.

    Raises:
        ValueError: if ``feature_names`` does not have ``num_features``
            names.

    Example:
        ```pycon
        >>> from xainam.utils.validation import validate_feature_names
        >>> validate_feature_names(("age", "sex"), 2)

        ```
    """
    if feature_names is not None and len(feature_names) != num_features:
        msg = f"Expected {num_features} feature names but received {len(feature_names)}"
        raise ValueError(msg)


def validate_single_output(num_outputs: int, *, name: str) -> None:
    r"""Validate that a model has one output, for the tools that only
    support one.

    Args:
        num_outputs: The number of outputs of the model.
        name: The name of the model, for the error message.

    Raises:
        TypeError: if ``num_outputs`` is not 1.

    Example:
        ```pycon
        >>> from xainam.utils.validation import validate_single_output
        >>> validate_single_output(1, name="NAM")

        ```
    """
    if num_outputs != 1:
        msg = f"{name} has {num_outputs} outputs but a model with one output is needed"
        raise TypeError(msg)


def validate_index(index: Any, size: int, *, name: str) -> None:
    r"""Validate that a value is an index of a sequence, in ``[0,
    size)``.

    Args:
        index: The value to validate.
        size: The length of the sequence.
        name: The name of the argument, used in the error messages.

    Raises:
        TypeError: if ``index`` is not an integer.
        ValueError: if ``index`` is negative or not lower than ``size``.

    Example:
        ```pycon
        >>> from xainam.utils.validation import validate_index
        >>> validate_index(2, 3, name="feature index")

        ```
    """
    validate_int(index, name=name)
    validate_ge(index, 0, name=name)
    validate_lt(index, size, name=name)


def validate_prediction_shape(prediction: torch.Tensor, num_outputs: int) -> None:
    r"""Validate that predictions have the shape ``(batch_size,
    num_outputs)``.

    Args:
        prediction: The predictions of a model.
        num_outputs: The expected number of outputs.

    Raises:
        ValueError: if ``prediction`` does not have this shape.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.utils.validation import validate_prediction_shape
        >>> validate_prediction_shape(torch.zeros(5, 2), 2)

        ```
    """
    if prediction.ndim != 2 or prediction.shape[1] != num_outputs:
        msg = (
            f"Expected a prediction of shape (batch_size, {num_outputs}) "
            f"but received {tuple(prediction.shape)}"
        )
        raise ValueError(msg)


def validate_class_indices(target: torch.Tensor, num_classes: int) -> None:
    r"""Validate that targets are indices of classes.

    Args:
        target: The targets.
        num_classes: The number of classes.

    Raises:
        ValueError: if a value is not an integer in
            ``[0, num_classes)``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.utils.validation import validate_class_indices
        >>> validate_class_indices(torch.tensor([0, 2]), 3)

        ```
    """
    if ((target < 0) | (target >= num_classes) | (target != target.long())).any():
        msg = f"Expected class indices in [0, {num_classes})"
        raise ValueError(msg)


def validate_target_shape(target: torch.Tensor, shape: tuple[int, ...]) -> None:
    r"""Validate the shape of targets.

    Args:
        target: The targets.
        shape: The expected shape.

    Raises:
        ValueError: if ``target`` does not have this shape.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.utils.validation import validate_target_shape
        >>> validate_target_shape(torch.zeros(5, 1), (5, 1))

        ```
    """
    if tuple(target.shape) != shape:
        msg = f"Expected a target of shape {shape} but received {tuple(target.shape)}"
        raise ValueError(msg)


def validate_initialization_data(input: torch.Tensor, shape: tuple[int, ...]) -> None:  # noqa: A002
    r"""Validate the data that a module is initialized from.

    Args:
        input: The values, of shape ``(num_samples, *shape)``, where NaN
            marks a missing value.
        shape: The sizes of the other dimensions.

    Raises:
        ValueError: if ``input`` does not have this shape, if a variable
            has no observed value, or if a value is infinite.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.utils.validation import validate_initialization_data
        >>> validate_initialization_data(torch.zeros(5, 3, 1), (3, 1))

        ```
    """
    validate_input_shape(input, shape)
    if input.ndim != len(shape) + 1 or (~torch.isnan(input)).sum(dim=0).amin() == 0:
        expected = ", ".join(("num_samples", *map(str, shape)))
        msg = (
            f"Expected features of shape ({expected}) with observed values for each variable "
            f"but received {tuple(input.shape)}"
        )
        raise ValueError(msg)
    if torch.isinf(input).any():
        msg = "Expected finite or NaN data but received infinite values"
        raise ValueError(msg)


def validate_input_shape(input: torch.Tensor, shape: tuple[int, ...]) -> None:  # noqa: A002
    r"""Validate the trailing dimensions of an input tensor.

    Args:
        input: The tensor to validate.
        shape: The expected sizes of the last dimensions of the
            tensor. The other dimensions are not constrained.

    Raises:
        ValueError: if the last dimensions of ``input`` are not
            ``shape``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.utils.validation import validate_input_shape
        >>> validate_input_shape(torch.zeros(8, 3, 4), (3, 4))

        ```
    """
    if input.ndim < len(shape) or tuple(input.shape[input.ndim - len(shape) :]) != shape:
        expected = ", ".join(("*", *map(str, shape)))
        msg = f"Expected an input of shape ({expected}) but received {tuple(input.shape)}"
        raise ValueError(msg)


def validate_probability(value: float, *, name: str) -> None:
    r"""Validate that a value is a probability of dropping something, in
    ``[0, 1)``.

    Args:
        value: The value to validate.
        name: The name of the argument, used in the error messages.

    Raises:
        ValueError: if ``value`` is not in ``[0, 1)``.

    Example:
        ```pycon
        >>> from xainam.utils.validation import validate_probability
        >>> validate_probability(0.5, name="dropout")

        ```
    """
    validate_ge(value, 0.0, name=name)
    validate_lt(value, 1.0, name=name)


def validate_feature_shape(
    features: torch.Tensor, num_features: int, *, min_samples: int = 0
) -> None:
    r"""Validate a matrix of features, of shape ``(num_samples,
    num_features)``.

    Args:
        features: The features.
        num_features: The expected number of features.
        min_samples: The minimum number of samples.

    Raises:
        ValueError: if ``features`` is not a matrix with ``num_features``
            columns and at least ``min_samples`` rows.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.utils.validation import validate_feature_shape
        >>> validate_feature_shape(torch.zeros(5, 3), 3, min_samples=1)

        ```
    """
    if (
        features.ndim == 2
        and features.shape[1] == num_features
        and features.shape[0] >= min_samples
    ):
        return
    expected = (
        f"features of shape (num_samples >= {min_samples}, {num_features})"
        if min_samples
        else f"an input of shape (batch_size, {num_features})"
    )
    msg = f"Expected {expected} but received {tuple(features.shape)}"
    raise ValueError(msg)
