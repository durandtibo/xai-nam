r"""Contain the losses of the evidential models.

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

__all__ = ["EvidentialClassificationLoss", "EvidentialRegressionLoss"]

import torch
from coola.validation import validate_finite, validate_ge, validate_gt
from torch.distributions import StudentT

from xainam.losses.base import BaseLoss


class EvidentialRegressionLoss(BaseLoss):
    r"""Implement the loss of the evidential regression.

    The predictions are the parameters ``(gamma, nu, alpha, beta)`` of a
    Normal-Inverse-Gamma distribution, for example of ``EviNAM``. The
    loss of a sample is the negative log-likelihood of the target under
    the marginal Student-t distribution, plus
    ``weight * |(y - gamma) / s|**exponent * (2 nu + alpha)``, which
    penalizes the evidence of the errors, with
    ``s = sqrt(beta (1 + nu) / (alpha nu))`` (equation 3 of the EviNAM
    paper). The paper gives no value for ``weight`` and ``exponent``.

    Args:
        weight: The multiplier of the regularizer.
        exponent: The exponent of the errors in the regularizer.

    Raises:
        ValueError: if ``weight`` is not finite or is negative, if
            ``exponent`` is not finite and strictly positive, or by
            ``forward`` if the prediction does not have the shape
            ``(batch_size, 4)``, the target the shape
            ``(batch_size, 1)``, or if ``nu``, ``alpha`` or ``beta`` is
            not strictly positive.

    Shape:
        - Prediction: ``(batch_size, 4)``.
        - Target: ``(batch_size, 1)``.
        - Output: a scalar.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.losses import EvidentialRegressionLoss
        >>> prediction = torch.tensor([[0.0, 1.0, 2.0, 1.0]])
        >>> aleatoric, epistemic = EvidentialRegressionLoss().compute_uncertainty(prediction)
        >>> aleatoric, epistemic
        (tensor([[1.]]), tensor([[1.]]))

        ```
    """

    compares_outputs_to_targets = False

    def __init__(self, *, weight: float = 0.01, exponent: float = 1.0) -> None:
        super().__init__()
        validate_finite(weight, name="weight")
        validate_ge(weight, 0.0, name="weight")
        validate_finite(exponent, name="exponent")
        validate_gt(exponent, 0.0, name="exponent")
        self.weight = float(weight)
        self.exponent = float(exponent)

    def extra_repr(self) -> str:
        return f"weight={self.weight}, exponent={self.exponent}"

    def validate_shapes(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        r"""Validate the shapes of the predictions and the targets.

        Args:
            prediction: The parameters.
            target: The targets.

        Raises:
            ValueError: if ``prediction`` does not have the shape
                ``(batch_size, 4)`` or ``target`` the shape
                ``(batch_size, 1)``.
        """
        self._validate_prediction(prediction)
        if target.shape != (prediction.shape[0], 1):
            msg = (
                f"Expected a target of shape ({prediction.shape[0]}, 1) "
                f"but received {tuple(target.shape)}"
            )
            raise ValueError(msg)

    def compute_residuals(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        r"""Compute the difference between the targets and ``gamma``, the
        predicted mean.

        Args:
            prediction: The parameters, of shape ``(batch_size, 4)``.
            target: The targets, of shape ``(batch_size, 1)``.

        Returns:
            The residuals, of shape ``(batch_size, 1)``.

        Raises:
            ValueError: if ``prediction`` does not have the shape
                ``(batch_size, 4)``.
        """
        self._validate_prediction(prediction)
        return target - prediction[:, :1]

    def compute_loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        r"""Compute the mean loss.

        Args:
            prediction: The parameters, of shape ``(batch_size, 4)``.
            target: The targets, of shape ``(batch_size, 1)``.

        Returns:
            The mean loss.

        Raises:
            ValueError: if ``nu``, ``alpha`` or ``beta`` is not strictly
                positive.
        """
        # torch does not reject a negative parameter, which would silently give NaN.
        if prediction.shape[0]:
            validate_gt(prediction[:, 1:].min().item(), 0.0, name="smallest parameter")
        gamma, nu, alpha, beta = prediction.split(1, dim=1)
        scale = (beta * (1.0 + nu) / (nu * alpha)).sqrt()
        likelihood = StudentT(2.0 * alpha, gamma, scale).log_prob(target)
        error = ((target - gamma) / scale).abs() ** self.exponent
        return (self.weight * error * (2.0 * nu + alpha) - likelihood).mean()

    def compute_uncertainty(self, prediction: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Compute the aleatoric and epistemic uncertainties of equation
        4 of the EviNAM paper.

        The aleatoric uncertainty is the noise of the data,
        ``sqrt(beta (1 + nu) / (alpha nu))``, and the epistemic one the
        lack of knowledge of the model, ``1 / sqrt(nu)``.

        Args:
            prediction: The parameters, of shape ``(batch_size, 4)``.

        Returns:
            The aleatoric and epistemic uncertainties, each of shape
                ``(batch_size, 1)``.

        Raises:
            ValueError: if ``prediction`` does not have the shape
                ``(batch_size, 4)``.
        """
        self._validate_prediction(prediction)
        _, nu, alpha, beta = prediction.split(1, dim=1)
        return (beta * (1.0 + nu) / (nu * alpha)).sqrt(), nu.sqrt().reciprocal()

    def _validate_prediction(self, prediction: torch.Tensor) -> None:
        r"""Validate the shape of the parameters.

        Args:
            prediction: The parameters.

        Raises:
            ValueError: if ``prediction`` does not have the shape
                ``(batch_size, 4)``.
        """
        if prediction.ndim != 2 or prediction.shape[1] != 4:
            msg = (
                "Expected a prediction of shape (batch_size, 4) "
                f"but received {tuple(prediction.shape)}"
            )
            raise ValueError(msg)


class EvidentialClassificationLoss(BaseLoss):
    r"""Implement the loss of the evidential classification.

    The predictions are the parameters ``alpha >= 1`` of a Dirichlet
    distribution over the class probabilities, for example of
    ``EviNAM``. It is the loss of Sensoy et al.: the expected squared
    error of the probabilities under the Dirichlet, plus ``weight``
    times its Kullback-Leibler divergence from the uniform Dirichlet
    once the evidence of the true class is removed. The paper increases
    ``weight`` from 0 to 1 during the first epochs: change the
    ``weight`` attribute to do so.

    Args:
        weight: The multiplier of the divergence.

    Raises:
        ValueError: if ``weight`` is not finite or is negative, or by
            ``forward`` if the shapes differ or an ``alpha`` is not
            strictly positive.

    Shape:
        - Prediction: ``(batch_size, num_classes)``.
        - Target: ``(batch_size, num_classes)`` one-hot floating point
            values.
        - Output: a scalar.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.losses import EvidentialClassificationLoss
        >>> alpha = torch.tensor([[3.0, 1.0]])
        >>> loss = EvidentialClassificationLoss()
        >>> loss.compute_probabilities(alpha)
        tensor([[0.7500, 0.2500]])
        >>> loss.compute_uncertainty(alpha)
        tensor([[0.5000]])

        ```
    """

    compares_outputs_to_targets = False

    def __init__(self, *, weight: float = 1.0) -> None:
        super().__init__()
        validate_finite(weight, name="weight")
        validate_ge(weight, 0.0, name="weight")
        self.weight = float(weight)

    def extra_repr(self) -> str:
        return f"weight={self.weight}"

    def compute_residuals(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        r"""Compute the difference between the targets and the expected
        probabilities.

        Args:
            prediction: The parameters ``alpha``.
            target: The one-hot targets, with the same shape.

        Returns:
            The residuals, with the shape of the inputs.
        """
        return target - self.compute_probabilities(prediction)

    def compute_loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        r"""Compute the mean loss.

        Args:
            prediction: The parameters ``alpha``, of shape
                ``(batch_size, num_classes)``.
            target: The one-hot targets, of the same shape.

        Returns:
            The mean loss.

        Raises:
            ValueError: if an ``alpha`` is not strictly positive.
        """
        if prediction.numel():
            validate_gt(prediction.min().item(), 0.0, name="smallest alpha")
        strength = prediction.sum(dim=1, keepdim=True)
        probability = prediction / strength
        error = (target - probability).square()
        variance = probability * (1.0 - probability) / (strength + 1.0)
        # The parameters without the evidence of the true class.
        alpha = target + (1.0 - target) * prediction
        total = alpha.sum(dim=1)
        num_classes = alpha.new_tensor(float(alpha.shape[1]))
        divergence = (
            torch.lgamma(total)
            - torch.lgamma(alpha).sum(dim=1)
            - torch.lgamma(num_classes)
            + ((alpha - 1.0) * (torch.digamma(alpha) - torch.digamma(total)[:, None])).sum(dim=1)
        )
        return ((error + variance).sum(dim=1) + self.weight * divergence).mean()

    def compute_probabilities(self, prediction: torch.Tensor) -> torch.Tensor:
        r"""Compute the expected probability of each class, ``alpha /
        sum(alpha)``.

        Args:
            prediction: The parameters ``alpha``, of shape
                ``(batch_size, num_classes)``.

        Returns:
            The probabilities, of the same shape.
        """
        return prediction / prediction.sum(dim=1, keepdim=True)

    def compute_uncertainty(self, prediction: torch.Tensor) -> torch.Tensor:
        r"""Compute the uncertainty ``num_classes / sum(alpha)``, which
        is 1 without any evidence and goes to 0 with more evidence.

        Args:
            prediction: The parameters ``alpha``, of shape
                ``(batch_size, num_classes)``.

        Returns:
            The uncertainties, of shape ``(batch_size, 1)``.
        """
        return prediction.shape[1] / prediction.sum(dim=1, keepdim=True)
