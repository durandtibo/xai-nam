r"""Contain the Bayesian Neural Additive Model.

Reference: BayesNAM: Leveraging Inconsistency for Reliable Explanations.
Kim H., Park J., Choi Y., Lee S., Lee J. 2024. (
https://arxiv.org/pdf/2411.06367)
"""

from __future__ import annotations

__all__ = ["BayesNAM"]

from functools import partial
from typing import TYPE_CHECKING

import torch

from xainam.models.additive import AdditiveModel
from xainam.models.blocks import FeatureTerms
from xainam.nn import VariationalGroupedLinear
from xainam.shapes import MLPShapeModule
from xainam.utils.mode import module_mode
from xainam.utils.terms import main_effect_terms
from xainam.utils.validation import validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Sequence


class _WeightMeanTerms(FeatureTerms):
    r"""Implement a block of variational subnetworks whose term
    parameters are the means of the weights.

    Args:
        terms: The terms, as tuples of feature indices.
        shape_module: The module that computes one function per term.

    Raises:
        ValueError: if the number of terms or their order does not match
            the shape module.
    """

    def term_parameters(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        r"""Return the means of the weights of each term.

        The parameters of the standard deviations are not listed, so a
        penalty on whole terms does not shrink them.

        Returns:
            Pairs of a parameter and the index of the term of each of its
                rows.
        """
        terms = torch.arange(len(self.terms))
        return [
            (parameter, terms.to(parameter.device))
            for name, parameter in self.shape_module.named_parameters()
            if not name.endswith("_rho")
        ]


class BayesNAM(AdditiveModel):
    r"""Implement the Bayesian Neural Additive Model, whose subnetworks
    have a distribution over their weights.

    It is a NAM trained with Bayes by Backprop and feature dropout. Each
    set of weights drawn from the distribution is a different
    explanation: when correlated features can be used one for the
    other, or where the data are sparse, the shape functions vary from a
    sample to the other. Train it with ``KLDivergencePenalty``.

    In training mode, each forward pass draws new weights. In evaluation
    mode, ``forward`` and the explanations use the means of
    the weights, so they are deterministic. ``sample_contributions``
    draws weights to measure the uncertainty.

    The paper uses residual convolutional subnetworks with batch
    normalization. This model uses the multilayer perceptrons of the
    NAM.

    Args:
        num_features: The number of input features.
        num_outputs: The number of outputs.
        hidden_sizes: The number of units of each hidden layer of the
            subnetworks.
        dropout: The dropout probability inside the subnetworks.
        feature_dropout: The probability to drop a whole subnetwork
            during training. The paper uses values from 0.1 to 0.5.
        initial_std: The initial standard deviation of the weights.
        prior_std: The standard deviation of the prior of the weights.
        missing_values: If ``True``, the model handles the missing
            values, encoded as NaN, with a learned contribution per
            term.

    Raises:
        TypeError: if a size is not an integer, or if ``missing_values``
            is not a ``bool``.
        ValueError: if a size is lower than 1, if ``dropout`` or
            ``feature_dropout`` is not in ``[0, 1)``, or if
            ``initial_std`` or ``prior_std`` is not finite and strictly
            positive.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import BayesNAM
        >>> model = BayesNAM(num_features=3, hidden_sizes=(8,), feature_dropout=0.2).eval()
        >>> model(torch.zeros(5, 3)).prediction.shape
        torch.Size([5, 1])
        >>> model.sample_contributions(torch.zeros(5, 3), num_samples=10).shape
        torch.Size([10, 5, 3, 1])

        ```
    """

    def __init__(
        self,
        num_features: int,
        num_outputs: int = 1,
        *,
        hidden_sizes: Sequence[int] = (64, 64, 32),
        dropout: float = 0.0,
        feature_dropout: float = 0.0,
        initial_std: float = 1e-4,
        prior_std: float = 1.0,
        missing_values: bool = False,
    ) -> None:
        terms = main_effect_terms(num_features)
        validate_positive_int(num_outputs, name="num_outputs")
        shape_module = MLPShapeModule(
            num_features,
            1,
            num_outputs,
            hidden_sizes=hidden_sizes,
            dropout=dropout,
            linear_layer=partial(
                VariationalGroupedLinear, initial_std=initial_std, prior_std=prior_std
            ),
        )
        super().__init__(
            num_features,
            [_WeightMeanTerms(terms, shape_module)],
            num_outputs,
            feature_dropout=feature_dropout,
            missing_values=missing_values,
        )

    @property
    def shape_module(self) -> MLPShapeModule:
        r"""The module that computes the functions of the terms."""
        return self._get_shape_module(MLPShapeModule)

    def sample_contributions(
        self,
        input: torch.Tensor,  # noqa: A002
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        r"""Compute the contributions with weights drawn from their
        distribution.

        The model is evaluated without dropout. The mode of the model and the ``sampling`` and
        ``generator`` attributes of its layers are restored afterwards.
        The mean and standard deviation over the first dimension give the
        shape functions and their uncertainty. Pass a ``generator`` or
        use ``torch.manual_seed`` to reproduce the samples.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``.
            num_samples: The number of sets of weights.
            generator: The random number generator that draws the
                weights. ``None`` uses the global generator of the device
                of the model.

        Returns:
            The contributions, of shape
                ``(num_samples, batch_size, num_terms, num_outputs)``.

        Raises:
            TypeError: if ``num_samples`` is not an integer.
            ValueError: if ``num_samples`` is lower than 1, or if
                ``input`` does not have the shape
                ``(batch_size, num_features)``.
        """
        validate_positive_int(num_samples, name="num_samples")
        layers = [m for m in self.modules() if isinstance(m, VariationalGroupedLinear)]
        states = [(layer.sampling, layer.generator) for layer in layers]
        with module_mode(self):
            self.eval()
            try:
                for layer in layers:
                    layer.sampling = True
                    layer.generator = generator
                return torch.stack([self(input).contributions for _ in range(num_samples)])
            finally:
                for layer, (sampling, previous) in zip(layers, states, strict=True):
                    layer.sampling = sampling
                    layer.generator = previous
