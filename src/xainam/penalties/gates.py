r"""Contain the penalties of the gates of the terms, as in GRAND-SLAMIN.

They apply to the models with a ``gates`` method, such as
``GrandSlamin``.
"""

from __future__ import annotations

__all__ = ["GateEntropyPenalty", "GateSelectionPenalty"]

from typing import TYPE_CHECKING

from coola.validation import validate_finite, validate_ge

from xainam.penalties.base import BasePenalty
from xainam.utils.capabilities import HasGates, require_capability

if TYPE_CHECKING:
    import torch
    from torch import nn

_EPSILON = 1e-6


class GateSelectionPenalty(BasePenalty):
    r"""Penalize the sum of the gates, which switches terms off.

    It is the selection penalty of GRAND-SLAMIN (equation 9): the sum of
    the gates of the main effects plus ``alpha`` times the sum of the
    gates of the pairs, before the hierarchy.

    Args:
        weight: The multiplier of the penalty.
        alpha: The relative strength of the selection of the pairs, at
            least 1.

    Raises:
        ValueError: if ``weight`` is not finite or is negative, or if
            ``alpha`` is not finite or is lower than 1.
        TypeError: by ``forward`` if the model has no ``gates``
            method.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import GrandSlamin
        >>> from xainam.penalties import GateSelectionPenalty
        >>> from xainam.tasks import Regression
        >>> model = GrandSlamin(num_features=2, task=Regression(), hidden_sizes=(4,))
        >>> with torch.no_grad():
        ...     _ = model.gate_weight.fill_(1.0)
        ...
        >>> GateSelectionPenalty(alpha=2.0)(model, torch.zeros(1, 3, 1))
        tensor(4., grad_fn=<MulBackward0>)

        ```
    """

    def __init__(self, weight: float = 1.0, *, alpha: float = 1.0) -> None:
        super().__init__(weight)
        validate_finite(alpha, name="alpha")
        validate_ge(alpha, 1.0, name="alpha")
        self.alpha = float(alpha)

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, alpha={self.alpha}"

    def compute_penalty(
        self,
        model: nn.Module,
        contributions: torch.Tensor,  # noqa: ARG002
    ) -> torch.Tensor:
        r"""Compute the unweighted penalty.

        Args:
            model: A model with ``gates`` and ``terms``.
            contributions: Ignored.

        Returns:
            The weighted sum of the gates.

        Raises:
            TypeError: if the model has no ``gates`` method.
        """
        gated = require_capability(model, HasGates)
        gates = gated.gates()
        factors = gates.new_tensor([1.0 if len(t) == 1 else self.alpha for t in gated.terms])
        return (gates * factors).sum()


class GateEntropyPenalty(BasePenalty):
    r"""Penalize the entropy of the gates, which pushes each of them
    towards 0 or 1.

    It is the sum over the terms of ``-(z log(z) + (1 - z) log(1 - z))``
    as in GRAND-SLAMIN. ``1e-6`` is added inside the logarithms, as in
    the reference code.

    Args:
        weight: The multiplier of the penalty.

    Raises:
        ValueError: if ``weight`` is not finite or is negative.
        TypeError: by ``forward`` if the model has no ``gates``
            method.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import GrandSlamin
        >>> from xainam.penalties import GateEntropyPenalty
        >>> from xainam.tasks import Regression
        >>> model = GrandSlamin(num_features=2, task=Regression(), hidden_sizes=(4,))
        >>> with torch.no_grad():
        ...     _ = model.gate_weight.zero_()
        ...
        >>> round(GateEntropyPenalty()(model, torch.zeros(1, 3, 1)).item(), 3)
        2.079

        ```
    """

    def compute_penalty(
        self,
        model: nn.Module,
        contributions: torch.Tensor,  # noqa: ARG002
    ) -> torch.Tensor:
        r"""Compute the unweighted penalty.

        Args:
            model: A model with ``gates`` and ``terms``.
            contributions: Ignored.

        Returns:
            The sum of the entropies of the gates.

        Raises:
            TypeError: if the model has no ``gates`` method.
        """
        gates = require_capability(model, HasGates).gates()
        entropy = gates * (gates + _EPSILON).log() + (1 - gates) * (1 - gates + _EPSILON).log()
        return -entropy.sum()
