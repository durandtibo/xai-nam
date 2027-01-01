r"""Contain the weight decay penalty."""

from __future__ import annotations

__all__ = ["WeightDecayPenalty"]

from typing import TYPE_CHECKING

from xainam.penalties.base import BasePenalty
from xainam.utils.parameters import collect_structural_parameters

if TYPE_CHECKING:
    import torch
    from torch import nn


class WeightDecayPenalty(BasePenalty):
    r"""Penalize half the sum of the squared weights, divided by the
    number of terms.

    It is the weight decay of the reference code of the Neural Additive
    Models, except that the structural parameters, such as the
    intercepts, knots, scales and gates, are not penalized. They are
    declared by the ``structural_parameters`` method of the modules (see
    ``xainam.utils.parameters``). Dividing by the number of terms makes
    ``weight`` independent of the number of subnetworks. The other
    trainable parameters of the model are used; frozen parameters are
    ignored.

    Args:
        weight: The multiplier of the penalty.

    Raises:
        ValueError: if ``weight`` is not finite or is negative.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> import torch
        >>> from xainam.models import NAM
        >>> from xainam.penalties import WeightDecayPenalty
        >>> from xainam.tasks import Regression
        >>> model = NAM(schema=Schema.numeric(2), task=Regression(), hidden_sizes=(4,))
        >>> penalty = WeightDecayPenalty(weight=0.01)
        >>> penalty(model, model(torch.zeros(3, 2)).contributions) > 0
        tensor(True)

        ```
    """

    def compute_penalty(self, model: nn.Module, contributions: torch.Tensor) -> torch.Tensor:
        total = contributions.new_zeros(())
        structural = {id(parameter) for parameter in collect_structural_parameters(model)}
        for parameter in model.parameters():
            if parameter.requires_grad and id(parameter) not in structural:
                total = total + parameter.square().sum()
        return total / (2 * contributions.shape[1])
