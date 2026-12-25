r"""Contain the losses of the distributional regression, where the model
predicts all the parameters of a distribution.

Reference: Neural Additive Models for Location Scale and Shape: A
Framework for Interpretable Neural Regression Beyond the Mean. Thielmann
A., Kruse R.-M., Kneib T., Säfken B. AISTATS 2024. (
https://arxiv.org/pdf/2301.11862)
"""

from __future__ import annotations

__all__ = ["BaseDistributionalLoss", "InverseGammaNLLLoss", "NormalNLLLoss"]

from abc import ABC, abstractmethod

import torch
from coola.validation import validate_finite, validate_gt
from torch.distributions import Distribution, InverseGamma, Normal
from torch.nn import functional

from xainam.losses.base import BaseLoss


class BaseDistributionalLoss(BaseLoss, ABC):
    r"""Define the base class of the negative log-likelihoods of a
    distribution with several parameters.

    The model has one output per parameter of the distribution, for
    example ``NAM(num_features, num_outputs=2)`` for a normal
    distribution. It is the Neural Additive Model for Location, Scale,
    and Shape (NAMLSS) with one subnetwork per feature, shared by the
    parameters. The outputs, so the contributions, are on an
    unconstrained scale. ``compute_parameters`` maps them to the
    parameters of the distribution, after the terms have been added.

    A child class sets ``num_parameters`` and implements
    ``compute_parameters``, ``distribution`` and ``compute_mean``.

    Args:
        eps: The value added to the positive parameters, for numerical
            stability.

    Raises:
        ValueError: if ``eps`` is not finite and strictly positive, or
            by ``forward`` if the prediction does not have the shape
            ``(batch_size, num_parameters)`` or the target the shape
            ``(batch_size, 1)``.

    Shape:
        - Prediction: ``(batch_size, num_parameters)``.
        - Target: ``(batch_size, 1)``.
        - Output: a scalar.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.losses import NormalNLLLoss
        >>> from xainam.models import NAM
        >>> loss = NormalNLLLoss()
        >>> model = NAM(num_features=3, num_outputs=loss.num_parameters)
        >>> output = model(torch.zeros(5, 3))
        >>> loss(output.prediction, torch.zeros(5, 1)).shape
        torch.Size([])

        ```
    """

    num_parameters: int

    def __init__(self, *, eps: float = 1e-6) -> None:
        super().__init__()
        validate_finite(eps, name="eps")
        validate_gt(eps, 0.0, name="eps")
        self.eps = float(eps)
        self.num_outputs = self.num_parameters

    def extra_repr(self) -> str:
        return f"eps={self.eps}"

    def validate_shapes(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        r"""Validate the shapes of the predictions and the targets.

        Args:
            prediction: The outputs of the model.
            target: The targets.

        Raises:
            ValueError: if ``prediction`` does not have the shape
                ``(batch_size, num_parameters)`` or ``target`` the shape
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
        r"""Compute the difference between the targets and the means of
        the predicted distributions.

        Args:
            prediction: The outputs of the model, of shape
                ``(batch_size, num_parameters)``.
            target: The targets, of shape ``(batch_size, 1)``.

        Returns:
            The residuals, of shape ``(batch_size, 1)``.

        Raises:
            ValueError: if ``prediction`` does not have the shape
                ``(batch_size, num_parameters)``.
        """
        return target - self.compute_mean(prediction)

    def compute_loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return -self.distribution(prediction).log_prob(target).mean()

    def _validate_prediction(self, prediction: torch.Tensor) -> None:
        r"""Validate the shape of the outputs of the model.

        Args:
            prediction: The outputs of the model.

        Raises:
            ValueError: if ``prediction`` does not have the shape
                ``(batch_size, num_parameters)``.
        """
        if prediction.ndim != 2 or prediction.shape[1] != self.num_parameters:
            msg = (
                f"Expected a prediction of shape (batch_size, {self.num_parameters}) "
                f"but received {tuple(prediction.shape)}"
            )
            raise ValueError(msg)

    @abstractmethod
    def compute_parameters(self, prediction: torch.Tensor) -> tuple[torch.Tensor, ...]:
        r"""Map the outputs of the model to the parameters of the
        distribution.

        Args:
            prediction: The outputs of the model, of shape
                ``(batch_size, num_parameters)``.

        Returns:
            The parameters, each of shape ``(batch_size, 1)``.

        Raises:
            ValueError: if ``prediction`` does not have the shape
                ``(batch_size, num_parameters)``.
        """

    @abstractmethod
    def distribution(self, prediction: torch.Tensor) -> Distribution:
        r"""Create the predicted distributions, for example to compute
        prediction intervals.

        Args:
            prediction: The outputs of the model, of shape
                ``(batch_size, num_parameters)``.

        Returns:
            The distributions, with a batch shape ``(batch_size, 1)``.

        Raises:
            ValueError: if ``prediction`` does not have the shape
                ``(batch_size, num_parameters)``.
        """

    @abstractmethod
    def compute_mean(self, prediction: torch.Tensor) -> torch.Tensor:
        r"""Compute the means of the predicted distributions.

        Args:
            prediction: The outputs of the model, of shape
                ``(batch_size, num_parameters)``.

        Returns:
            The means, of shape ``(batch_size, 1)``.

        Raises:
            ValueError: if ``prediction`` does not have the shape
                ``(batch_size, num_parameters)``.
        """


class NormalNLLLoss(BaseDistributionalLoss):
    r"""Implement the negative log-likelihood of a normal distribution.

    The first output of the model is the mean. The variance is
    ``softplus`` of the second output, plus ``eps``. The paper is not
    consistent about the transform of the scale; this is the one of its
    experiments (section 8.4).

    Args:
        eps: The value added to the variance.

    Raises:
        ValueError: if ``eps`` is not finite and strictly positive, or
            by ``forward`` if the prediction does not have the shape
            ``(batch_size, 2)`` or the target the shape
            ``(batch_size, 1)``.

    Shape:
        - Prediction: ``(batch_size, 2)``.
        - Target: ``(batch_size, 1)``.
        - Output: a scalar.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.losses import NormalNLLLoss
        >>> mean, variance = NormalNLLLoss().compute_parameters(torch.zeros(1, 2))
        >>> mean, variance
        (tensor([[0.]]), tensor([[0.6931]]))

        ```
    """

    num_parameters = 2

    def compute_parameters(self, prediction: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Compute the means and the variances.

        Args:
            prediction: The outputs of the model, of shape
                ``(batch_size, 2)``.

        Returns:
            The means and the variances, each of shape
                ``(batch_size, 1)``.

        Raises:
            ValueError: if ``prediction`` does not have the shape
                ``(batch_size, 2)``.
        """
        self._validate_prediction(prediction)
        mean, raw_variance = prediction.split(1, dim=1)
        return mean, functional.softplus(raw_variance) + self.eps

    def distribution(self, prediction: torch.Tensor) -> Normal:
        mean, variance = self.compute_parameters(prediction)
        return Normal(mean, variance.sqrt())

    def compute_mean(self, prediction: torch.Tensor) -> torch.Tensor:
        return self.compute_parameters(prediction)[0]


class InverseGammaNLLLoss(BaseDistributionalLoss):
    r"""Implement the negative log-likelihood of an inverse gamma
    distribution, for strictly positive and skewed targets.

    With ``s = softplus`` of the first output, the shape parameter
    ``alpha`` is ``s`` if ``s > 1`` and ``1 / s`` otherwise, so it is at
    least 1 (equation 4 of the paper). The scale parameter ``beta`` is
    ``softplus`` of the second output. ``eps`` is added to both, so the
    mean ``beta / (alpha - 1)`` is finite.

    Args:
        eps: The value added to ``alpha`` and ``beta``.

    Raises:
        ValueError: if ``eps`` is not finite and strictly positive, or
            by ``forward`` if the prediction does not have the shape
            ``(batch_size, 2)``, the target does not have the shape
            ``(batch_size, 1)`` or a target is not strictly positive.

    Shape:
        - Prediction: ``(batch_size, 2)``.
        - Target: ``(batch_size, 1)``.
        - Output: a scalar.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.losses import InverseGammaNLLLoss
        >>> loss = InverseGammaNLLLoss()
        >>> loss(torch.zeros(4, 2), torch.ones(4, 1)).shape
        torch.Size([])

        ```
    """

    num_parameters = 2

    def compute_parameters(self, prediction: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Compute the shape and scale parameters.

        Args:
            prediction: The outputs of the model, of shape
                ``(batch_size, 2)``.

        Returns:
            ``alpha`` and ``beta``, each of shape ``(batch_size, 1)``.

        Raises:
            ValueError: if ``prediction`` does not have the shape
                ``(batch_size, 2)``.
        """
        self._validate_prediction(prediction)
        raw_alpha, raw_beta = prediction.split(1, dim=1)
        # The clamp avoids the infinite gradient of 1 / s in the branch that is not selected.
        s = functional.softplus(raw_alpha).clamp(min=self.eps)
        alpha = torch.where(s > 1.0, s, s.reciprocal()) + self.eps
        return alpha, functional.softplus(raw_beta) + self.eps

    def compute_loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        r"""Compute the mean negative log-likelihood.

        Args:
            prediction: The outputs of the model, of shape
                ``(batch_size, 2)``.
            target: The targets, of shape ``(batch_size, 1)``.

        Returns:
            The mean negative log-likelihood.

        Raises:
            ValueError: if a target is not strictly positive.
        """
        # torch does not reject the values outside the support of this distribution.
        if target.numel():
            validate_gt(target.min().item(), 0.0, name="smallest target")
        return super().compute_loss(prediction, target)

    def distribution(self, prediction: torch.Tensor) -> InverseGamma:
        return InverseGamma(*self.compute_parameters(prediction))

    def compute_mean(self, prediction: torch.Tensor) -> torch.Tensor:
        alpha, beta = self.compute_parameters(prediction)
        return beta / (alpha - 1.0)
