r"""Contain the Kullback-Leibler penalty of the variational models."""

from __future__ import annotations

__all__ = ["KLDivergencePenalty"]

from typing import TYPE_CHECKING, cast

from coola.validation import validate_isinstance

from xainam.models import AdditiveModel
from xainam.penalties.base import BasePenalty

if TYPE_CHECKING:
    import torch
    from torch import nn


class KLDivergencePenalty(BasePenalty):
    r"""Penalize the Kullback-Leibler divergence between the distribution
    of the weights of the variational layers of a model and their prior.

    It is the ``kl`` of the model, zero without variational layer. A
    variational layer is any module of a block with a ``kl_divergence``
    method, such as ``VariationalGroupedLinear``. The method must return
    the divergence of the module's own weights, not of its submodules.

    With a loss that is the mean negative log-likelihood over ``N``
    training samples, ``weight = 1 / N`` gives the negative evidence
    lower bound of Bayes by Backprop, divided by ``N``.

    Args:
        weight: The multiplier of the penalty, usually ``1 / N``. It has
            no default, because it depends on the number of samples: a
            weight that is too large removes the model, which then
            predicts a constant.

    Raises:
        ValueError: if ``weight`` is not finite or is negative.
        TypeError: by ``forward`` if the model is not an
            ``AdditiveModel``.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> import torch
        >>> from xainam.models import BayesNAM
        >>> from xainam.penalties import KLDivergencePenalty
        >>> from xainam.tasks import Regression
        >>> model = BayesNAM(schema=Schema.numeric(2), task=Regression(), hidden_sizes=(4,))
        >>> penalty = KLDivergencePenalty(weight=0.01)
        >>> penalty(model, model(torch.zeros(3, 2)).contributions) > 0
        tensor(True)

        ```
    """

    def __init__(self, weight: float) -> None:
        super().__init__(weight)

    def compute_penalty(self, model: nn.Module, contributions: torch.Tensor) -> torch.Tensor:
        r"""Compute the unweighted penalty.

        Args:
            model: An additive model.
            contributions: The contributions of the model.

        Returns:
            The sum of the divergences of the layers.

        Raises:
            TypeError: if the model is not an ``AdditiveModel``.
        """
        validate_isinstance(model, AdditiveModel, name="model")
        return cast("AdditiveModel", model).kl().to(contributions)
