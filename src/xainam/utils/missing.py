r"""Contain functions to handle missing values, encoded as NaN."""

from __future__ import annotations

__all__ = [
    "apply_missing_mask",
    "compute_observed_range",
    "validate_missing_mask",
    "validate_missing_shape",
]

import torch
from coola.validation import validate_in


def compute_observed_range(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Compute the minimum and maximum of the observed values of each
    feature.

    Args:
        data: The data, of shape ``(num_samples >= 1, num_features)``,
            where NaN marks a missing value.

    Returns:
        The minimum and the maximum of each feature.

    Raises:
        ValueError: if a feature has no observed value.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.utils.missing import compute_observed_range
        >>> compute_observed_range(torch.tensor([[1.0, float("nan")], [3.0, 5.0]]))
        (tensor([1., 5.]), tensor([3., 5.]))

        ```
    """
    missing = torch.isnan(data)
    if missing.all(dim=0).any():
        features = missing.all(dim=0).nonzero().flatten().tolist()
        msg = f"The features {features} have no observed value"
        raise ValueError(msg)
    low = torch.where(missing, torch.inf, data).amin(dim=0)
    high = torch.where(missing, -torch.inf, data).amax(dim=0)
    return low, high


def validate_missing_mask(features: torch.Tensor, missing: torch.Tensor | None) -> None:
    r"""Check that a mask of missing values matches the features.

    The mask marks the missing values with ``True``, and the features
    are NaN exactly at these positions. Without a mask, the features
    have no NaN. The values of the features are read, so this function
    is not meant to be called in the ``forward`` of a module.

    Args:
        features: The features, of any shape.
        missing: The mask, of the shape of ``features`` and type
            ``bool``, or ``None`` if no value is missing.

    Raises:
        ValueError: if ``missing`` does not have the shape of
            ``features`` or the type ``bool``, if a masked value is not
            NaN, or if a value that is not masked is NaN.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.utils.missing import validate_missing_mask
        >>> features = torch.tensor([[1.0, float("nan")]])
        >>> validate_missing_mask(features, torch.tensor([[False, True]]))

        ```
    """
    nan = torch.isnan(features)
    if missing is None:
        if nan.any():
            msg = (
                "The features have NaN values but no mask of missing values: "
                "mark the missing values with a mask"
            )
            raise ValueError(msg)
        return
    validate_missing_shape(features, missing)
    if (nan & ~missing).any():
        msg = "The features have NaN values that are not marked as missing by the mask"
        raise ValueError(msg)
    if (missing & ~nan).any():
        msg = "The features must be NaN where the mask marks a missing value"
        raise ValueError(msg)


def validate_missing_shape(features: torch.Tensor, missing: torch.Tensor) -> None:
    r"""Check the shape and the type of a mask of missing values.

    The values are not read, so this function can be used in the
    ``forward`` of a module.

    Args:
        features: The features, of any shape.
        missing: The mask of the missing values.

    Raises:
        ValueError: if ``missing`` does not have the shape of
            ``features`` or the type ``bool``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.utils.missing import validate_missing_shape
        >>> validate_missing_shape(torch.zeros(2, 3), torch.zeros(2, 3, dtype=torch.bool))

        ```
    """
    validate_in(tuple(missing.shape), (tuple(features.shape),), name="missing.shape")
    validate_in(missing.dtype, (torch.bool,), name="missing.dtype")


def apply_missing_mask(features: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:
    r"""Write NaN at the positions of the missing values.

    The values are not read, so this function can be used in the
    ``forward`` of a module.

    Args:
        features: The features, of any shape. It is not modified.
        missing: The mask, of the shape of ``features`` and type
            ``bool``, where ``True`` means missing.

    Returns:
        The features, with NaN where ``missing`` is ``True``.

    Raises:
        ValueError: if ``missing`` does not have the shape of
            ``features`` or the type ``bool``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.utils.missing import apply_missing_mask
        >>> apply_missing_mask(torch.tensor([1.0, 2.0]), torch.tensor([False, True]))
        tensor([1., nan])

        ```
    """
    validate_missing_shape(features, missing)
    return torch.where(missing, torch.nan, features)
