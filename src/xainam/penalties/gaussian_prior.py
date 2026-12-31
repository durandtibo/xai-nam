r"""Contain the penalty of a Gaussian prior on the parameters of each
term.

Reference: Improving Neural Additive Models with Bayesian Principles.
Bouchiat K., Immer A., Yèche H., Rätsch G., Fortuin V. ICML 2024. (
https://arxiv.org/pdf/2305.16905)
"""

from __future__ import annotations

__all__ = ["GaussianPriorPenalty"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite, validate_ge

from xainam.penalties.base import BasePenalty
from xainam.utils.capabilities import HasTermParameters, require_capability

if TYPE_CHECKING:
    from torch import nn


class GaussianPriorPenalty(BasePenalty):
    r"""Penalize the parameters of each term with its own precision.

    It computes ``sum_t precision[t] * ||theta_t||^2 / 2``, where
    ``theta_t`` are the parameters of the term ``t``, as given by
    ``model.term_parameters()``, plus its contribution for missing
    values. It is the negative logarithm, up to a
    constant, of the prior of the Laplace-approximated NAM. The
    parameters shared by terms and the bias are not penalized.

    To find the most probable parameters with a loss averaged over
    ``N`` samples, use ``weight = 1 / N`` with a ``Binary`` task, and
    ``weight = 2 * noise_std**2 / N`` with a ``Regression``.

    Args:
        weight: The multiplier of the penalty. It has no default, because
            it depends on the number of samples (see above): a weight that
            is too large removes the model.
        precision: The precision of the prior, one value for all the
            terms or a tensor of shape ``(num_terms,)``, for example
            ``LaplaceApproximation.prior_precision``.

    Raises:
        ValueError: if ``weight`` or a precision is not finite or is
            negative, if ``precision`` is a tensor with more than one
            dimension, or by ``forward`` if the number of precisions is
            not the number of terms.
        TypeError: by ``forward`` if the model has no
            parameter specific to each term.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import NAM
        >>> from xainam.penalties import GaussianPriorPenalty
        >>> from xainam.tasks import Regression
        >>> model = NAM(num_features=2, task=Regression(), hidden_sizes=(4,))
        >>> penalty = GaussianPriorPenalty(weight=0.01, precision=torch.tensor([1.0, 10.0]))
        >>> penalty(model, model(torch.zeros(3, 2)).contributions) > 0
        tensor(True)

        ```
    """

    def __init__(self, weight: float, *, precision: float | torch.Tensor = 1.0) -> None:
        super().__init__(weight)
        self.register_buffer("precision", torch.ones(()))
        self.precision: torch.Tensor
        self.set_precision(precision)

    def set_precision(self, precision: float | torch.Tensor) -> None:
        r"""Change the precision of the prior.

        Args:
            precision: One value, or a tensor of shape ``(num_terms,)``.

        Raises:
            ValueError: if a precision is not finite or is negative, or
                if ``precision`` has more than one dimension.
        """
        values = torch.as_tensor(precision).detach().clone().to(self.precision.device)
        if values.ndim > 1:
            msg = f"Expected a precision of shape () or (num_terms,) but received {values.shape}"
            raise ValueError(msg)
        for value in values.flatten().tolist():
            validate_finite(value, name="precision")
            validate_ge(value, 0.0, name="precision")
        self.precision = values.float()

    def compute_penalty(self, model: nn.Module, contributions: torch.Tensor) -> torch.Tensor:
        r"""Compute the unweighted penalty.

        Args:
            model: A model with a ``term_parameters`` method.
            contributions: The contributions of the model, of shape
                ``(batch_size, num_terms, num_outputs)``.

        Returns:
            The penalty.

        Raises:
            ValueError: if the number of precisions is not the number of
                terms.
            TypeError: if the model has no parameter specific
                to each term.
        """
        num_terms = contributions.shape[1]
        if self.precision.ndim == 1 and self.precision.shape[0] != num_terms:
            msg = f"Expected {num_terms} precisions but received {self.precision.shape[0]}"
            raise ValueError(msg)
        precision = self.precision.to(contributions.device).expand(num_terms)
        total = contributions.new_zeros(())
        additive = require_capability(model, HasTermParameters)
        for parameter, terms in additive.term_parameters():
            total = total + (precision[terms] * parameter.square().flatten(1).sum(dim=1)).sum()
        return total / 2
