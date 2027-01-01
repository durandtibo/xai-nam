r"""Contain the feature and group importance of an additive model.

Reference of the group importance: The Most Important Features in
Generalized Additive Models Might Be Groups of Features. Bosschieter T.,
Franca L., Wolk J., Wu Y., Mehta B., Dehoney J., Kiss O., Arnow F.,
Caruana R. 2025. (
https://arxiv.org/pdf/2506.19937)
"""

from __future__ import annotations

__all__ = ["feature_importance", "group_importance"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_isinstance

from xainam.models import AdditiveModel
from xainam.utils.missing import split_with_mask
from xainam.utils.validation import validate_feature_shape, validate_index

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


@torch.no_grad()
def feature_importance(
    model: AdditiveModel,
    features: torch.Tensor,
    *,
    batch_size: int = 4096,
    missing: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""Compute the importance of each term: the mean absolute value of
    its centered contribution on the data.

    Args:
        model: The model.
        features: The features, of shape ``(num_samples, num_features)``.
        batch_size: The number of rows evaluated at once.
        missing: The mask of the missing values of ``features``, of the
            same shape and type ``bool``. ``features`` must be NaN exactly
            where it is ``True``. ``None`` gives no mask.

    Returns:
        The importance, of shape ``(num_terms, num_outputs)``, in the
            order of ``model.terms``.

    Raises:
        TypeError: if the model is not an additive model,
            or if ``batch_size`` is not an integer.
        ValueError: if ``batch_size`` is lower than 1,
            or if ``features`` does not have the shape
            ``(num_samples, num_features)`` or has no sample.
        ValueError: if a mask does not match its features (see
            ``validate_features``), or is given to a model that does
            not handle the missing values.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> import torch
        >>> from xainam.explain import feature_importance
        >>> from xainam.models import NAM
        >>> from xainam.tasks import Regression
        >>> data = torch.rand(10, 3, generator=torch.Generator().manual_seed(0))
        >>> model = NAM(schema=Schema.numeric(3), task=Regression())
        >>> feature_importance(model, data).shape
        torch.Size([3, 1])

        ```
    """
    validate_isinstance(model, AdditiveModel, name="model")
    return _mean_absolute_deviation(
        model, features, lambda centered: centered, batch_size=batch_size, missing=missing
    )


@torch.no_grad()
def group_importance(
    model: AdditiveModel,
    features: torch.Tensor,
    groups: Sequence[Sequence[int]],
    *,
    batch_size: int = 4096,
    missing: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""Compute the importance of groups of features: the mean absolute
    value of the sum of the centered contributions of each group.

    The contributions are summed before the absolute value, so
    correlated shape functions that cancel each other give a small
    importance to their group. The importance of a group is at most the
    sum of the importances of its terms, and the group of a single
    feature has the importance of its main effect.

    The contributions of a group are those of the terms whose features
    are all in the group, so an interaction is counted only if the group
    contains all its features.

    Args:
        model: The model.
        features: The features, of shape ``(num_samples, num_features)``.
        groups: The groups, as sequences of feature indices. The groups
            may overlap. A group without any term has a zero importance.
        batch_size: The number of rows evaluated at once.
        missing: The mask of the missing values of ``features``, of the
            same shape and type ``bool``. ``features`` must be NaN exactly
            where it is ``True``. ``None`` gives no mask.

    Returns:
        The importance, of shape ``(num_groups, num_outputs)``, in the
            order of ``groups``.

    Raises:
        TypeError: if the model is not an additive model,
            or if ``batch_size`` is not an integer,
            or if a feature index is not an integer.
        ValueError: if ``batch_size`` is lower than 1,
            or if ``features`` does not have the shape
            ``(num_samples, num_features)`` or has no sample, if there
            is no group, if a group is empty or has a feature twice, or
            if a feature index is out of range.
        ValueError: if a mask does not match its features (see
            ``validate_features``), or is given to a model that does
            not handle the missing values.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> import torch
        >>> from xainam.explain import group_importance
        >>> from xainam.models import NAM
        >>> from xainam.tasks import Regression
        >>> data = torch.rand(10, 3, generator=torch.Generator().manual_seed(0))
        >>> model = NAM(schema=Schema.numeric(3), task=Regression())
        >>> group_importance(model, data, groups=[[0, 1], [2]]).shape
        torch.Size([2, 1])

        ```
    """
    validate_isinstance(model, AdditiveModel, name="model")
    validate_feature_shape(features, model.num_features, min_samples=1)
    groups = [list(group) for group in groups]
    if not groups:
        msg = "Expected at least one group"
        raise ValueError(msg)
    for group in groups:
        for index in group:
            validate_index(index, model.num_features, name="feature index")
        if not group or len(set(group)) != len(group):
            msg = f"A group needs distinct features but received {group}"
            raise ValueError(msg)
    members = [[i for i, term in enumerate(model.terms) if set(term) <= set(g)] for g in groups]
    return _mean_absolute_deviation(
        model,
        features,
        lambda centered: torch.stack([centered[:, terms].sum(dim=1) for terms in members], dim=1),
        batch_size=batch_size,
        missing=missing,
    )


def _mean_absolute_deviation(
    model: AdditiveModel,
    features: torch.Tensor,
    combine: Callable[[torch.Tensor], torch.Tensor],
    *,
    batch_size: int,
    missing: torch.Tensor | None,
) -> torch.Tensor:
    r"""Compute the mean absolute value of combinations of the centered
    contributions of a model.

    The data are read twice, a batch at a time: once for the mean of each
    term, then for the deviations. Only one value per combination is
    kept.

    Args:
        model: The model.
        features: The features.
        combine: A function that maps the centered contributions of a
            batch, of shape ``(batch_size, num_terms, num_outputs)``, to
            values of shape ``(batch_size, num_values, num_outputs)``.
        batch_size: The number of rows evaluated at once.
        missing: The mask of the missing values of ``features``.

    Returns:
        The means of the absolute values, of shape
            ``(num_values, num_outputs)``, in the dtype of the
            contributions.

    Raises:
        TypeError: if ``batch_size`` is not an integer, or if ``features`` is
            not floating point.
        ValueError: if ``batch_size`` is lower than 1, if ``features`` does
            not have the shape ``(num_samples >= 1, num_features)``, or
            if ``missing`` does not match it or cannot be handled by the
            model.
    """
    means = model.compute_mean_contributions(features, batch_size=batch_size, missing=missing)
    totals = []
    for batch, mask in split_with_mask(features, missing, batch_size):
        contributions = model.compute_contributions(batch, batch_size=batch_size, missing=mask)
        totals.append(combine(contributions - means).abs().sum(dim=0))
    return (torch.stack(totals).sum(dim=0) / len(features)).to(contributions.dtype)
