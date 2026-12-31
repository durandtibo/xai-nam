r"""Contain the tasks of the distributional regression, where the model
predicts all the parameters of a distribution.

Reference: Neural Additive Models for Location Scale and Shape: A
Framework for Interpretable Neural Regression Beyond the Mean. Thielmann
A., Kruse R.-M., Kneib T., Säfken B. AISTATS 2024. (
https://arxiv.org/pdf/2301.11862)
"""

from __future__ import annotations

__all__ = ["Gaussian", "InverseGamma"]

import math
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite, validate_gt
from torch.nn import functional

from xainam.metrics import rmse
from xainam.tasks.base import Task

if TYPE_CHECKING:
    from collections.abc import Callable


class Gaussian(Task):
    r"""Implement the regression of the mean and the variance of a normal
    distribution of one target.

    The first output is the mean. The variance is ``softplus`` of the
    second output, plus ``eps``. The intercept starts at the mean and the
    variance of the target.

    Args:
        eps: The value added to the variance.

    Raises:
        ValueError: if ``eps`` is not finite and strictly positive.

    Shape:
        - Outputs: ``(num_rows, 2)``.
        - Target: ``(num_rows, 1)``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.tasks import Gaussian
        >>> task = Gaussian()
        >>> task.predict(torch.zeros(1, 2))
        tensor([[0.]])
        >>> task.uncertainty(torch.zeros(1, 2))
        {'aleatoric': tensor([[0.8326]])}

        ```
    """

    def __init__(self, *, eps: float = 1e-6) -> None:
        super().__init__(2, target_width=1)
        validate_finite(eps, name="eps")
        validate_gt(eps, 0.0, name="eps")
        self.eps = float(eps)

    def extra_repr(self) -> str:
        return f"eps={self.eps}"

    def initialize(self, target: torch.Tensor) -> torch.Tensor:
        values = target[:, 0].to(torch.get_default_dtype())
        variance = (values.var(correction=0) - self.eps).clamp(min=self.eps)
        # The inverse of softplus, written so it does not overflow.
        raw = variance + torch.log(-torch.expm1(-variance))
        return torch.stack([values.mean(), raw])

    def loss(self, outputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        self.validate_shapes(outputs, target)
        variance = self._variance(outputs)
        error = (target - outputs[:, :1]).square()
        return 0.5 * (math.log(2.0 * math.pi) + variance.log() + error / variance)[:, 0]

    def predict(self, outputs: torch.Tensor) -> torch.Tensor:
        return outputs[:, :1]

    def metrics(self) -> dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]:
        return {"rmse": rmse}

    def uncertainty(self, outputs: torch.Tensor) -> dict[str, torch.Tensor]:
        r"""Compute the standard deviation of the target.

        Args:
            outputs: The outputs of the model.

        Returns:
            ``aleatoric``, of shape ``(num_rows, 1)``.
        """
        return {"aleatoric": self._variance(outputs).sqrt()}

    def _variance(self, outputs: torch.Tensor) -> torch.Tensor:
        r"""Compute the variances from the outputs.

        Args:
            outputs: The outputs of the model.

        Returns:
            The variances, of shape ``(num_rows, 1)``.
        """
        return functional.softplus(outputs[:, 1:]) + self.eps


class InverseGamma(Task):
    r"""Implement the regression of an inverse gamma distribution, for a
    strictly positive and skewed target.

    With ``s = softplus`` of the first output, the shape parameter
    ``alpha`` is ``s`` if ``s > 1`` and ``1 / s`` otherwise, so it is at
    least 1 (equation 4 of the paper). The scale parameter ``beta`` is
    ``softplus`` of the second output. ``eps`` is added to both, so the
    mean ``beta / (alpha - 1)`` is finite.

    Args:
        eps: The value added to ``alpha`` and ``beta``.

    Raises:
        ValueError: if ``eps`` is not finite and strictly positive.

    Shape:
        - Outputs: ``(num_rows, 2)``.
        - Target: ``(num_rows, 1)``, strictly positive.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.tasks import InverseGamma
        >>> InverseGamma().loss(torch.zeros(2, 2), torch.ones(2, 1)).shape
        torch.Size([2])

        ```
    """

    def __init__(self, *, eps: float = 1e-6) -> None:
        super().__init__(2, target_width=1)
        validate_finite(eps, name="eps")
        validate_gt(eps, 0.0, name="eps")
        self.eps = float(eps)

    def extra_repr(self) -> str:
        return f"eps={self.eps}"

    def validate_target(self, target: torch.Tensor) -> None:
        r"""Validate that the targets are strictly positive.

        Args:
            target: The targets.

        Raises:
            ValueError: if ``target`` does not have the shape
                ``(num_rows, 1)`` or has a value that is not finite and
                strictly positive.
        """
        super().validate_target(target)
        if (target <= 0).any():
            msg = "Expected strictly positive targets"
            raise ValueError(msg)

    def loss(self, outputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        self.validate_shapes(outputs, target)
        alpha, beta = self._parameters_of(outputs)
        likelihood = (
            alpha * beta.log() - torch.lgamma(alpha) - (alpha + 1.0) * target.log() - beta / target
        )
        return -likelihood[:, 0]

    def predict(self, outputs: torch.Tensor) -> torch.Tensor:
        alpha, beta = self._parameters_of(outputs)
        return beta / (alpha - 1.0)

    def metrics(self) -> dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]:
        return {"rmse": rmse}

    def _parameters_of(self, outputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Compute the shape and scale parameters.

        Args:
            outputs: The outputs of the model.

        Returns:
            ``alpha`` and ``beta``, each of shape ``(num_rows, 1)``.
        """
        # The clamp avoids the infinite gradient of 1 / s in the branch that is not selected.
        s = functional.softplus(outputs[:, :1]).clamp(min=self.eps)
        alpha = torch.where(s > 1.0, s, s.reciprocal()) + self.eps
        return alpha, functional.softplus(outputs[:, 1:]) + self.eps
