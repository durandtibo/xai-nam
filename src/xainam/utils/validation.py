r"""Contain functions to validate arguments and inputs."""

from __future__ import annotations

__all__ = ["validate_input_shape", "validate_positive_int"]

from typing import TYPE_CHECKING, Any

from coola.validation import validate_ge, validate_int

if TYPE_CHECKING:
    import torch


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
