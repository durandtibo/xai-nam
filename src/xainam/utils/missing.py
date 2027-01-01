r"""Contain functions to handle missing values, encoded as NaN."""

from __future__ import annotations

__all__ = ["compute_observed_range", "validate_features"]

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Sequence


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


def validate_features(features: torch.Tensor, *, nullable: Sequence[int] | None = None) -> None:
    r"""Check the values of the features.

    A missing value is NaN. The features are floating point, no value is
    infinite, and only a nullable feature has NaN values. The values of
    the features are read, so this function is not meant to be called in
    the ``forward`` of a module.

    Args:
        features: The features, whose last dimension is the feature.
        nullable: The columns of the features that can be missing.
            ``None`` means all of them.

    Raises:
        TypeError: if ``features`` is not floating point.
        ValueError: if a value is infinite, or if a feature that is not
            nullable has a NaN.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.utils.missing import validate_features
        >>> validate_features(torch.tensor([[1.0, float("nan")]]), nullable=(1,))

        ```
    """
    if not features.is_floating_point():
        msg = f"Expected floating point features but received {features.dtype}"
        raise TypeError(msg)
    if torch.isinf(features).any():
        msg = "Expected finite features but received infinite values"
        raise ValueError(msg)
    if nullable is None:
        return
    nan = torch.isnan(features).reshape(-1, features.shape[-1]).any(dim=0)
    invalid = [column for column in nan.nonzero().flatten().tolist() if column not in set(nullable)]
    if invalid:
        msg = (
            f"The features {invalid} have NaN values but are not nullable: declare them "
            "nullable in the schema"
        )
        raise ValueError(msg)
