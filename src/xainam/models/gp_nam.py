r"""Contain the Gaussian process Neural Additive Model.

Reference: Gaussian Process Neural Additive Models. Zhang W., Barr B.,
Paisley J. AAAI 2024. (
https://arxiv.org/pdf/2402.12518)
"""

from __future__ import annotations

__all__ = ["GPNAM"]

import math
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite, validate_gt

from xainam.losses import MSELoss
from xainam.models.additive import AdditiveModel
from xainam.models.blocks import FeatureTerms
from xainam.shapes import FourierShapeModule
from xainam.utils.device import move_to_module
from xainam.utils.missing import validate_features
from xainam.utils.terms import main_effect_terms
from xainam.utils.validation import validate_input_shape, validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Sequence


class GPNAM(AdditiveModel):
    r"""Implement the Gaussian process NAM: each shape function is a
    Gaussian process approximated with random Fourier features.

    The model is linear in its parameters, so its training is convex.
    For a regression, ``fit_ridge`` computes the solution in closed form;
    it can also be trained by gradient descent like the other models.

    Args:
        num_features: The number of input features.
        num_outputs: The number of outputs.
        num_frequencies: The number of Fourier features of each feature.
        kernel_width: The width of the RBF kernel, one value or one per
            feature.
        feature_dropout: The probability to drop a whole term during
            training.
        missing_values: If ``True``, the model handles the missing
            values, marked by ``missing``, with a learned contribution per
            term.

    Raises:
        TypeError: if a size is not an integer, or if ``missing_values``
            is not a ``bool``.
        ValueError: if a size is lower than 1, if a kernel width is not
            finite and strictly positive or their number is not
            ``num_features``, or if ``feature_dropout`` is not in
            ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import GPNAM
        >>> model = GPNAM(num_features=8)
        >>> model(torch.zeros(5, 8)).contributions.shape
        torch.Size([5, 8, 1])

        ```
    """

    def __init__(
        self,
        num_features: int,
        num_outputs: int = 1,
        *,
        num_frequencies: int = 100,
        kernel_width: float | Sequence[float] = 1.0,
        feature_dropout: float = 0.0,
        missing_values: bool = False,
    ) -> None:
        terms = main_effect_terms(num_features)
        validate_positive_int(num_outputs, name="num_outputs")
        shape_module = FourierShapeModule(
            num_features,
            num_outputs,
            num_frequencies=num_frequencies,
            kernel_width=kernel_width,
        )
        super().__init__(
            num_features,
            [FeatureTerms(terms, shape_module)],
            num_outputs,
            feature_dropout=feature_dropout,
            missing_values=missing_values,
        )

    @torch.no_grad()
    def fit_ridge(
        self, data: torch.Tensor, targets: torch.Tensor, *, regularization: float = 1.0
    ) -> None:
        r"""Set the bias and the weights to the ridge regression solution
        of a regression with the squared error.

        It solves ``(regularization I + P^T P) w = P^T targets``, with a
        QR decomposition of ``P`` augmented with
        ``sqrt(regularization) I``, where
        the rows of ``P`` are ``1`` followed by the Fourier features of
        all the features of a sample. With ``regularization=1``, it is
        equation 8 of the paper: the posterior mean under a standard
        normal prior and unit noise. The bias is regularized too. Only
        the active terms are fitted: the inactive ones keep their
        weights and their constant contribution.

        It computes on the CPU, in the dtype of ``data`` and ``targets``
        promoted to at least ``float32``.

        Note:
            In ``float32``, the solution can be inaccurate when the
            regularization is very small and the features are
            collinear. Use a ``float64`` model and data for more
            precision.

        Args:
            data: The features of the training data, of shape
                ``(num_samples, num_features)``.
            targets: The targets, of shape
                ``(num_samples, num_outputs)``.
            regularization: The strength of the ridge penalty.

        Raises:
            ValueError: if ``data`` or ``targets`` do not have the
                expected shapes, if they do not have the same number of
                samples or have no sample, if they have NaN or infinite
                values, or if ``regularization`` is not finite and
                strictly positive.
        """
        validate_finite(regularization, name="regularization")
        validate_gt(regularization, 0.0, name="regularization")
        validate_input_shape(data, (self.num_features,))
        expected = (data.shape[0], self.num_outputs)
        if data.ndim != 2 or data.shape[0] == 0 or targets.shape != expected:
            msg = (
                f"Expected data of shape (num_samples >= 1, {self.num_features}) and targets "
                f"of shape (num_samples, {self.num_outputs}) but received "
                f"{tuple(data.shape)} and {tuple(targets.shape)}"
            )
            raise ValueError(msg)
        validate_features(data, None)
        MSELoss().validate_target(targets)
        shape_module = self._fourier_module()
        active = self.active.nonzero().flatten()
        values = move_to_module(data, self)
        features = shape_module.compute_features(values.unsqueeze(-1))[:, active].flatten(1)
        dtype = torch.promote_types(
            torch.promote_types(features.dtype, targets.dtype), torch.float32
        )
        features = features.detach().cpu().to(dtype)
        design = torch.cat([features.new_ones((len(features), 1)), features], dim=1)
        # The normal equations would square the condition number of the design: solve the least
        # squares problem of the augmented design instead.
        penalty = math.sqrt(regularization) * torch.eye(design.shape[1], dtype=dtype)
        # The inactive terms add their constants to every prediction.
        constant = self.constants[~self.active].sum(dim=0)
        values = targets.detach().cpu().to(dtype) - constant.detach().cpu().to(dtype)
        values = torch.cat([values, values.new_zeros((design.shape[1], values.shape[1]))])
        q, r = torch.linalg.qr(torch.cat([design, penalty]))
        solution = torch.linalg.solve_triangular(r, q.T @ values, upper=True)
        self.bias.copy_(solution[0])
        weight = shape_module.weight
        weight[active] = solution[1:].reshape(len(active), *weight.shape[1:]).to(weight)

    def _fourier_module(self) -> FourierShapeModule:
        r"""Return the module that computes the functions of the terms.

        Returns:
            The shape module of the block of the model.
        """
        return next(
            block.shape_module
            for block in self._blocks()
            if isinstance(block, FeatureTerms)
            and isinstance(block.shape_module, FourierShapeModule)
        )
