r"""Contain the marginal clarity penalty."""

from __future__ import annotations

__all__ = ["MarginalClarityPenalty"]

from typing import TYPE_CHECKING, cast

from coola.validation import validate_isinstance

from xainam.models import AdditiveModel
from xainam.penalties.base import BasePenalty

if TYPE_CHECKING:
    import torch
    from torch import nn


class MarginalClarityPenalty(BasePenalty):
    r"""Penalize the non-orthogonality between each pair and the main
    effects of its features.

    It is the marginal clarity regularization of GAMI-Net. For each pair
    ``(j, k)`` of the model and each of its features whose main effect
    is a term of the model, the penalty adds the absolute value of the
    mean over the batch of the product of the main effect and the pair,
    summed over the outputs. Each term is first centered on the batch,
    because the terms of a model being trained do not have a zero mean.

    Args:
        weight: The multiplier of the penalty.

    Raises:
        ValueError: if ``weight`` is not finite or is negative.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> import torch
        >>> from xainam.models import NAM
        >>> from xainam.penalties import MarginalClarityPenalty
        >>> from xainam.tasks import Regression
        >>> model = NAM(schema=Schema.numeric(2), task=Regression(), pairs="all", hidden_sizes=(4,))
        >>> contributions = torch.tensor([[[1.0], [0.0], [1.0]], [[-1.0], [0.0], [-1.0]]])
        >>> MarginalClarityPenalty()(model, contributions)
        tensor(1.)

        ```
    """

    def compute_penalty(self, model: nn.Module, contributions: torch.Tensor) -> torch.Tensor:
        validate_isinstance(model, AdditiveModel, name="model")
        terms = cast("AdditiveModel", model).terms
        mains = {term[0]: i for i, term in enumerate(terms) if len(term) == 1}
        links = [
            (mains[feature], i)
            for i, term in enumerate(terms)
            if len(term) == 2
            for feature in term
            if feature in mains
        ]
        if not links:
            return contributions.new_zeros(())
        centered = contributions - contributions.mean(dim=0)
        products = centered[:, [main for main, _ in links]] * centered[:, [p for _, p in links]]
        return products.mean(dim=0).abs().sum()
