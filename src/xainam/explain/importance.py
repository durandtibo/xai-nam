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
from coola.validation import validate_ge, validate_int, validate_lt

from xainam.utils.contributions import compute_mean_contributions
from xainam.utils.mode import module_mode
from xainam.utils.validation import validate_features

if TYPE_CHECKING:
    from collections.abc import Sequence

    from xainam.models import BaseAdditiveModel
    from xainam.training import Ensemble


@torch.no_grad()
def feature_importance(model: BaseAdditiveModel | Ensemble, data: torch.Tensor) -> torch.Tensor:
    r"""Compute the importance of each term: the mean absolute value of
    its centered contribution on the data.

    Args:
        model: The model.
        data: The features, of shape ``(num_samples, num_features)``.

    Returns:
        The importance, of shape ``(num_terms, num_outputs)``, in the
            order of ``model.terms``.

    Raises:
        ValueError: if ``data`` does not have the shape
            ``(num_samples, num_features)`` or has no sample.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.explain import feature_importance
        >>> from xainam.models import NAM
        >>> data = torch.rand(10, 3, generator=torch.Generator().manual_seed(0))
        >>> model = NAM(num_features=3)
        >>> feature_importance(model, data).shape
        torch.Size([3, 1])

        ```
    """
    validate_features(data, model.num_features, min_samples=1)
    with module_mode(model):
        model.eval()
        contributions = model(data).contributions
    centered = contributions - compute_mean_contributions(model, data)
    return centered.abs().mean(dim=0).to(contributions.dtype)


@torch.no_grad()
def group_importance(
    model: BaseAdditiveModel | Ensemble, data: torch.Tensor, groups: Sequence[Sequence[int]]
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
        data: The features, of shape ``(num_samples, num_features)``.
        groups: The groups, as sequences of feature indices. The groups
            may overlap. A group without any term has a zero importance.

    Returns:
        The importance, of shape ``(num_groups, num_outputs)``, in the
            order of ``groups``.

    Raises:
        TypeError: if a feature index is not an integer.
        ValueError: if ``data`` does not have the shape
            ``(num_samples, num_features)`` or has no sample, if there
            is no group, if a group is empty or has a feature twice, or
            if a feature index is out of range.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.explain import group_importance
        >>> from xainam.models import NAM
        >>> data = torch.rand(10, 3, generator=torch.Generator().manual_seed(0))
        >>> model = NAM(num_features=3)
        >>> group_importance(model, data, groups=[[0, 1], [2]]).shape
        torch.Size([2, 1])

        ```
    """
    validate_features(data, model.num_features, min_samples=1)
    groups = [list(group) for group in groups]
    if not groups:
        msg = "Expected at least one group"
        raise ValueError(msg)
    for group in groups:
        for index in group:
            validate_int(index, name="feature index")
            validate_ge(index, 0, name="feature index")
            validate_lt(index, model.num_features, name="feature index")
        if not group or len(set(group)) != len(group):
            msg = f"A group needs distinct features but received {group}"
            raise ValueError(msg)
    with module_mode(model):
        model.eval()
        contributions = model(data).contributions
    centered = contributions - compute_mean_contributions(model, data)
    importances = []
    for group in groups:
        terms = [i for i, term in enumerate(model.terms) if set(term) <= set(group)]
        importances.append(centered[:, terms].sum(dim=1).abs().mean(dim=0))
    return torch.stack(importances).to(contributions.dtype)
