r"""Contain the Kullback-Leibler penalty of the variational models."""

from __future__ import annotations

__all__ = ["KLDivergencePenalty"]

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from xainam.penalties.base import BasePenalty
from xainam.utils.capabilities import HasVariationalLayers, require_capability

if TYPE_CHECKING:
    import torch
    from torch import nn


@runtime_checkable
class _HasKLDivergence(Protocol):
    r"""A variational layer."""

    def kl_divergence(self) -> torch.Tensor:
        r"""Return the divergence of the weights from their prior."""
        ...


class KLDivergencePenalty(BasePenalty):
    r"""Penalize the Kullback-Leibler divergence between the distribution
    of the weights of the variational layers of a model and their prior.

    A variational layer is any module with a ``kl_divergence`` method,
    such as ``VariationalGroupedLinear``. The method must return the
    divergence of the module's own weights, not of its submodules.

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
        TypeError: by ``forward`` if the model has no variational layer.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import BayesNAM
        >>> from xainam.penalties import KLDivergencePenalty
        >>> from xainam.tasks import Regression
        >>> model = BayesNAM(num_features=2, task=Regression(), hidden_sizes=(4,))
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
            model: A model with variational layers.
            contributions: The contributions of the model.

        Returns:
            The sum of the divergences of the layers.

        Raises:
            TypeError: if the model has no variational layer.
        """
        divergences = [
            module.kl_divergence()
            for module in require_capability(model, HasVariationalLayers).modules()
            if isinstance(module, _HasKLDivergence)
        ]
        return sum(divergences, contributions.new_zeros(()))
