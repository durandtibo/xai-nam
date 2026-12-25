r"""Contain the weight decay penalty."""

from __future__ import annotations

__all__ = ["WeightDecayPenalty"]

from typing import TYPE_CHECKING

from xainam.penalties.base import BasePenalty

if TYPE_CHECKING:
    import torch
    from torch import nn


class WeightDecayPenalty(BasePenalty):
    r"""Penalize half the sum of the squared parameters, divided by the
    number of terms.

    It is the weight decay of the reference code of the Neural Additive
    Models, except that the intercept of the model (the parameter named
    ``bias``, or ``raw_intercept``) is not penalized. Dividing by the number of terms makes
    ``weight`` independent of the number of subnetworks. The trainable
    parameters of the model are used; frozen parameters are ignored.

    Args:
        weight: The multiplier of the penalty.

    Raises:
        ValueError: if ``weight`` is not finite or is negative.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import NAM
        >>> from xainam.penalties import WeightDecayPenalty
        >>> model = NAM(num_features=2, hidden_sizes=(4,))
        >>> penalty = WeightDecayPenalty(weight=0.01)
        >>> penalty(model, model(torch.zeros(3, 2)).contributions) > 0
        tensor(True)

        ```
    """

    def compute_penalty(self, model: nn.Module, contributions: torch.Tensor) -> torch.Tensor:
        total = contributions.new_zeros(())
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and name not in ("bias", "raw_intercept"):
                total = total + parameter.square().sum()
        return total / (2 * contributions.shape[1])
