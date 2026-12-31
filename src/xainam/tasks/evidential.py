r"""Contain the tasks of the evidential models.

References:
    - Deep Evidential Regression. Amini A., Schwarting W., Soleimany A.,
        Rus D. NeurIPS 2020. (https://arxiv.org/pdf/1910.02600)
    - Evidential Deep Learning to Quantify Classification Uncertainty.
        Sensoy M., Kaplan L., Kandemir M. NeurIPS 2018. (
        https://arxiv.org/pdf/1806.01768)
    - EviNAM: Intelligibility and Uncertainty via Evidential Neural
        Additive Models. Schleibaum S. et al. 2026. (
        https://arxiv.org/pdf/2601.08556)
"""

from __future__ import annotations

__all__ = ["EvidentialClassification", "EvidentialRegression"]

import math
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite, validate_ge, validate_gt, validate_int
from torch.nn import functional

from xainam.metrics import accuracy, rmse
from xainam.tasks.base import Task
from xainam.utils.validation import validate_class_indices

if TYPE_CHECKING:
    from collections.abc import Callable


class EvidentialRegression(Task):
    r"""Implement the evidential regression of one target.

    The outputs are the parameters ``(gamma, nu, alpha, beta)`` of a
    Normal-Inverse-Gamma distribution. The activation of each parameter
    is applied to each term before the terms are added, as in the EviNAM
    paper, so every parameter is a sum of contributions: ``gamma`` is not
    transformed, and the others are positive thanks to ``softplus``. The
    intercept goes through the same activation, and ``1`` is added once
    to ``alpha``.

    The loss of a row is the negative log-likelihood of the target under
    the marginal Student-t distribution, plus
    ``weight * |(y - gamma) / s|**exponent * (2 nu + alpha)``, which
    penalizes the evidence of the errors, with
    ``s = sqrt(beta (1 + nu) / (alpha nu))`` (equation 3 of the EviNAM
    paper). The paper gives no value for ``weight`` and ``exponent``.

    Args:
        weight: The multiplier of the regularizer.
        exponent: The exponent of the errors in the regularizer.

    Raises:
        ValueError: if ``weight`` is not finite or is negative, or if
            ``exponent`` is not finite and strictly positive.

    Shape:
        - Outputs: ``(num_rows, 4)``, activated.
        - Target: ``(num_rows, 1)``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.tasks import EvidentialRegression
        >>> from xainam.tasks import Regression
        >>> task = EvidentialRegression()
        >>> task.uncertainty(torch.tensor([[0.0, 1.0, 2.0, 1.0]]))
        {'aleatoric': tensor([[1.]]), 'epistemic': tensor([[1.]])}

        ```
    """

    def __init__(self, *, weight: float = 0.01, exponent: float = 1.0) -> None:
        super().__init__(4, target_width=1)
        validate_finite(weight, name="weight")
        validate_ge(weight, 0.0, name="weight")
        validate_finite(exponent, name="exponent")
        validate_gt(exponent, 0.0, name="exponent")
        self.weight = float(weight)
        self.exponent = float(exponent)

    def extra_repr(self) -> str:
        return f"weight={self.weight}, exponent={self.exponent}"

    def activate(self, contributions: torch.Tensor) -> torch.Tensor:
        positive = functional.softplus(contributions[..., 1:])
        return torch.cat([contributions[..., :1], positive], dim=-1)

    def activate_intercept(self, bias: torch.Tensor) -> torch.Tensor:
        return self.activate(bias) + bias.new_tensor([0.0, 0.0, 1.0, 0.0])

    def loss(self, outputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        self.validate_shapes(outputs, target)
        gamma, nu, alpha, beta = outputs.split(1, dim=1)
        scale = (beta * (1.0 + nu) / (nu * alpha)).sqrt()
        # The Student-t of torch checks its arguments in Python, which does not compile.
        freedom = 2.0 * alpha
        residual = (target - gamma) / scale
        likelihood = (
            torch.lgamma((freedom + 1.0) / 2.0)
            - torch.lgamma(freedom / 2.0)
            - 0.5 * (freedom * math.pi).log()
            - scale.log()
            - (freedom + 1.0) / 2.0 * torch.log1p(residual.square() / freedom)
        )
        error = residual.abs() ** self.exponent
        return (self.weight * error * (2.0 * nu + alpha) - likelihood)[:, 0]

    def predict(self, outputs: torch.Tensor) -> torch.Tensor:
        return outputs[:, :1]

    def metrics(self) -> dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]:
        return {"rmse": rmse}

    def uncertainty(self, outputs: torch.Tensor) -> dict[str, torch.Tensor]:
        r"""Compute the uncertainties of equation 4 of the EviNAM paper.

        The aleatoric uncertainty is the noise of the data,
        ``sqrt(beta (1 + nu) / (alpha nu))``, and the epistemic one the
        lack of knowledge of the model, ``1 / sqrt(nu)``.

        Args:
            outputs: The outputs of the model.

        Returns:
            ``aleatoric`` and ``epistemic``, each of shape
                ``(num_rows, 1)``.
        """
        _, nu, alpha, beta = outputs.split(1, dim=1)
        return {
            "aleatoric": (beta * (1.0 + nu) / (nu * alpha)).sqrt(),
            "epistemic": nu.sqrt().reciprocal(),
        }


class EvidentialClassification(Task):
    r"""Implement the evidential classification with several exclusive
    classes.

    The outputs are the parameters ``alpha >= 1`` of a Dirichlet
    distribution over the class probabilities: the terms and the
    intercept go through ``softplus``, and ``1`` is added once. The loss
    is that of Sensoy et al.: the expected squared error of the
    probabilities under the Dirichlet, plus ``weight`` times its
    Kullback-Leibler divergence from the uniform Dirichlet once the
    evidence of the true class is removed. The paper increases
    ``weight`` from 0 to 1 during the first epochs: change the ``weight``
    attribute to do so.

    Args:
        num_classes: The number of classes.
        weight: The multiplier of the divergence.

    Raises:
        TypeError: if ``num_classes`` is not an integer.
        ValueError: if ``num_classes`` is lower than 2, or if ``weight``
            is not finite or is negative.

    Shape:
        - Outputs: ``(num_rows, num_classes)``, activated.
        - Target: ``(num_rows, 1)``, the indices of the classes.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.tasks import EvidentialClassification
        >>> task = EvidentialClassification(2)
        >>> alpha = torch.tensor([[3.0, 1.0]])
        >>> task.predict(alpha)
        tensor([[0.7500, 0.2500]])
        >>> task.uncertainty(alpha)
        {'epistemic': tensor([[0.5000]])}

        ```
    """

    def __init__(self, num_classes: int, *, weight: float = 1.0) -> None:
        validate_int(num_classes, name="num_classes")
        validate_ge(num_classes, 2, name="num_classes")
        super().__init__(num_classes, target_width=1)
        validate_finite(weight, name="weight")
        validate_ge(weight, 0.0, name="weight")
        self.weight = float(weight)

    def extra_repr(self) -> str:
        return f"num_classes={self.num_outputs}, weight={self.weight}"

    def validate_target(self, target: torch.Tensor) -> None:
        r"""Validate that the targets are class indices.

        Args:
            target: The targets.

        Raises:
            ValueError: if ``target`` does not have the shape
                ``(num_rows, 1)`` or has a value that is not an integer
                in ``[0, num_classes)``.
        """
        super().validate_target(target)
        validate_class_indices(target, self.num_outputs)

    def activate(self, contributions: torch.Tensor) -> torch.Tensor:
        return functional.softplus(contributions)

    def activate_intercept(self, bias: torch.Tensor) -> torch.Tensor:
        return functional.softplus(bias) + 1.0

    def loss(self, outputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        self.validate_shapes(outputs, target)
        labels = functional.one_hot(target[:, 0].long(), self.num_outputs).to(outputs.dtype)
        strength = outputs.sum(dim=1, keepdim=True)
        probability = outputs / strength
        error = (labels - probability).square()
        variance = probability * (1.0 - probability) / (strength + 1.0)
        # The parameters without the evidence of the true class.
        alpha = labels + (1.0 - labels) * outputs
        total = alpha.sum(dim=1)
        divergence = (
            torch.lgamma(total)
            - torch.lgamma(alpha).sum(dim=1)
            - math.lgamma(self.num_outputs)
            + ((alpha - 1.0) * (torch.digamma(alpha) - torch.digamma(total)[:, None])).sum(dim=1)
        )
        return (error + variance).sum(dim=1) + self.weight * divergence

    def predict(self, outputs: torch.Tensor) -> torch.Tensor:
        return outputs / outputs.sum(dim=1, keepdim=True)

    def metrics(self) -> dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]:
        return {"accuracy": accuracy}

    def residuals(self, outputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        r"""Compute the difference between the one-hot classes and the
        mean probabilities.

        Args:
            outputs: The outputs of the model.
            target: The indices of the classes.

        Returns:
            The residuals, of shape ``(num_rows, num_classes)``.

        Raises:
            ValueError: if the shapes are wrong (see
                ``validate_shapes``).
        """
        self.validate_shapes(outputs, target)
        labels = functional.one_hot(target[:, 0].long(), self.num_outputs)
        return labels.to(outputs.dtype) - self.predict(outputs)

    def uncertainty(self, outputs: torch.Tensor) -> dict[str, torch.Tensor]:
        r"""Compute the uncertainty ``num_classes / sum(alpha)``, which
        is 1 without any evidence and goes to 0 with more evidence.

        Args:
            outputs: The outputs of the model.

        Returns:
            ``epistemic``, of shape ``(num_rows, 1)``.
        """
        return {"epistemic": outputs.shape[1] / outputs.sum(dim=1, keepdim=True)}
