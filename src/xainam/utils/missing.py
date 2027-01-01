r"""Contain functions to handle missing values, encoded as NaN."""

from __future__ import annotations

__all__ = [
    "apply_missing_mask",
    "call_with_mask",
    "compute_observed_range",
    "split_with_mask",
    "validate_features",
    "validate_missing_shape",
]

from typing import TYPE_CHECKING, Any

import torch
from coola.validation import validate_in

if TYPE_CHECKING:
    from torch import nn


def compute_observed_range(features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Compute the minimum and maximum of the observed values of each
    feature.

    Args:
        features: The data, of shape ``(num_samples >= 1, num_features)``,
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
    missing = torch.isnan(features)
    if missing.all(dim=0).any():
        columns = missing.all(dim=0).nonzero().flatten().tolist()
        msg = f"The features {columns} have no observed value"
        raise ValueError(msg)
    low = torch.where(missing, torch.inf, features).amin(dim=0)
    high = torch.where(missing, -torch.inf, features).amax(dim=0)
    return low, high


def validate_features(features: torch.Tensor, missing: torch.Tensor | None) -> None:
    r"""Check the values of the features and their mask of missing
    values.

    The features are floating point. The mask marks the missing values
    with ``True``, and the features are NaN exactly at these positions. Without a mask, the features
    have no NaN. No feature is infinite. The values of the features are
    read, so this function is not meant to be called in the ``forward``
    of a module.

    Args:
        features: The features, of any shape.
        missing: The mask, of the shape of ``features`` and type
            ``bool``, or ``None`` if no value is missing.

    Raises:
        TypeError: if ``features`` is not floating point.
        ValueError: if ``missing`` does not have the shape of
            ``features`` or the type ``bool``, if a masked value is not
            NaN, if a value that is not masked is NaN, or if a value is
            infinite.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.utils.missing import validate_features
        >>> features = torch.tensor([[1.0, float("nan")]])
        >>> validate_features(features, torch.tensor([[False, True]]))

        ```
    """
    if not features.is_floating_point():
        msg = f"Expected floating point features but received {features.dtype}"
        raise TypeError(msg)
    if torch.isinf(features).any():
        msg = "Expected finite features but received infinite values"
        raise ValueError(msg)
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


def call_with_mask(
    module: nn.Module, features: torch.Tensor, missing: torch.Tensor | None = None
) -> Any:
    r"""Call a model, with the mask of the missing values if there is
    one.

    Without a mask, the ``missing`` argument is not given, so a model
    that does not have it can be used.

    Args:
        module: The model.
        features: The features, on the device of the model.
        missing: The mask of the missing values, on any device, or
            ``None``.

    Returns:
        The output of the model.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> import torch
        >>> from xainam.models import NAM
        >>> from xainam.utils.missing import call_with_mask
        >>> from xainam.tasks import Regression
        >>> call_with_mask(NAM(schema=Schema.numeric(2), task=Regression()), torch.zeros(3, 2)).outputs.shape
        torch.Size([3, 1])

        ```
    """
    if missing is None:
        return module(features)
    return module(features, missing=missing.to(features.device))


def split_with_mask(
    features: torch.Tensor, missing: torch.Tensor | None, batch_size: int
) -> list[tuple[torch.Tensor, torch.Tensor | None]]:
    r"""Split features and their mask of missing values into batches.

    Args:
        features: The features.
        missing: The mask of the missing values, with the rows of
            ``features``, or ``None``.
        batch_size: The number of rows of a batch.

    Returns:
        The features and the mask of each batch. The masks are ``None``
            if ``missing`` is ``None``.

    Raises:
        ValueError: if ``missing`` does not have as many batches as
            ``features``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.utils.missing import split_with_mask
        >>> [(x.shape[0], m) for x, m in split_with_mask(torch.zeros(3, 2), None, 2)]
        [(2, None), (1, None)]

        ```
    """
    batches = features.split(batch_size)
    masks = [None] * len(batches) if missing is None else missing.split(batch_size)
    return list(zip(batches, masks, strict=True))
