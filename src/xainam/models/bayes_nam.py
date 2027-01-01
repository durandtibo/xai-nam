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
from coola.validation import validate_isinstance

from xainam.data import Schema
from xainam.models.additive import AdditiveModel
from xainam.models.blocks import FeatureTerms
from xainam.nn import VariationalGroupedLinear
from xainam.shapes import MLPShapeModule
from xainam.tasks import Task
from xainam.utils.device import move_to_device
from xainam.utils.missing import split_with_mask, validate_features
from xainam.utils.mode import module_mode
from xainam.utils.pairs import resolve_pairs
from xainam.utils.terms import main_effect_terms
from xainam.utils.validation import validate_feature_shape, validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Sequence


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
        schema: The schema of the features.
        task: The task of the model, which gives the number of outputs.
        pairs: The pairs of features that have an interaction term,
            after the main effects, as in ``NAM``: ``'all'`` or a list of
            pairs of feature indices. Empty by default: no interaction.
        hidden_sizes: The number of units of each hidden layer of the
            subnetworks.
        dropout: The dropout probability inside the subnetworks.
        term_dropout: The probability to drop a whole subnetwork
            during training. The paper uses values from 0.1 to 0.5.
        initial_std: The initial standard deviation of the weights.
        prior_std: The standard deviation of the prior of the weights.
        missing_values: If ``True``, the model handles the missing
            values, marked by ``missing``, with a learned contribution per
            term.

    Raises:
        TypeError: if a size is not an integer, or if ``missing_values``
            is not a ``bool``.
        ValueError: if ``pairs`` is invalid or a pair appears twice, if
            a size is lower than 1, if ``dropout`` or
            ``term_dropout`` is not in ``[0, 1)``, or if
            ``initial_std`` or ``prior_std`` is not finite and strictly
            positive.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> import torch
        >>> from xainam.models import BayesNAM
        >>> from xainam.tasks import Regression
        >>> model = BayesNAM(schema=Schema.numeric(3), task=Regression(), hidden_sizes=(8,), term_dropout=0.2).eval()
        >>> model(torch.zeros(5, 3)).outputs.shape
        torch.Size([5, 1])
        >>> model.sample_contributions(torch.zeros(5, 3), num_samples=10).shape
        torch.Size([10, 5, 3, 1])
        >>> BayesNAM(schema=Schema.numeric(3), task=Regression(), pairs=[(0, 2)], hidden_sizes=(4,)).terms
        ((0,), (1,), (2,), (0, 2))

        ```
    """

    def __init__(
        self,
        schema: Schema,
        task: Task,
        *,
        pairs: str | Sequence[Sequence[int]] = (),
        hidden_sizes: Sequence[int] = (64, 64, 32),
        dropout: float = 0.0,
        term_dropout: float = 0.0,
        initial_std: float = 1e-4,
        prior_std: float = 1.0,
        missing_values: bool = False,
    ) -> None:
        validate_isinstance(schema, Schema, name="schema")
        num_features = len(schema)
        terms = main_effect_terms(num_features)
        validate_isinstance(task, Task, name="task")
        num_outputs = task.num_outputs
        pairs = resolve_pairs(num_features, pairs)
        build = partial(
            MLPShapeModule,
            out_features=num_outputs,
            hidden_sizes=hidden_sizes,
            dropout=dropout,
            linear_layer=partial(
                VariationalGroupedLinear, initial_std=initial_std, prior_std=prior_std
            ),
        )
        blocks = [FeatureTerms(terms, build(len(terms), 1))]
        if pairs:
            blocks.append(FeatureTerms(pairs, build(len(pairs), 2)))
        super().__init__(
            schema,
            blocks,
            task,
            term_dropout=term_dropout,
            missing_values=missing_values,
        )

    @torch.no_grad()
    def sample_contributions(
        self,
        input: torch.Tensor,  # noqa: A002
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
        missing: torch.Tensor | None = None,
        batch_size: int = 4096,
    ) -> torch.Tensor:
        r"""Compute the contributions with weights drawn from their
        distribution.

        The model is evaluated without dropout and without gradients. The mode of the model and the ``sampling`` and
        ``generator`` attributes of its layers are restored afterwards.
        The mean and standard deviation over the first dimension give the
        shape functions and their uncertainty. Pass a ``generator`` or
        use ``torch.manual_seed`` to reproduce the samples.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``, on any device. They are
                moved to the device and dtype of the model.
            num_samples: The number of sets of weights.
            generator: The random number generator that draws one seed
                per sample. ``None`` uses the global generator of the
                device of the model.
            missing: The mask of the missing values, as in ``forward``.
            batch_size: The number of rows evaluated at once. A sample is
                one draw of the weights applied to all the rows, so the
                samples do not depend on it.

        Returns:
            The contributions, of shape
                ``(num_samples, batch_size, num_terms, num_outputs)``, on
                the device of ``input``.

        Raises:
            TypeError: if ``num_samples`` or ``batch_size`` is not an
                integer.
            ValueError: if ``num_samples`` or ``batch_size`` is lower than
                1, or if
                ``input`` does not have the shape
                ``(batch_size, num_features)``, if ``missing`` does not
                have the shape of ``input`` or the type ``bool``, or if
                ``missing`` is given and the model does not handle the
                missing values.
        """
        validate_positive_int(num_samples, name="num_samples")
        validate_positive_int(batch_size, name="batch_size")
        validate_feature_shape(input, self.num_features)
        validate_features(input, missing)
        layers = [m for m in self.modules() if isinstance(m, VariationalGroupedLinear)]
        states = [(layer.sampling, layer.generator) for layer in layers]
        device = self.bias.device if generator is None else generator.device
        # One seed per sample: resetting the generator before each batch draws the same weights.
        seeds = torch.randint(2**62, (num_samples,), generator=generator, device=device).tolist()
        sampler = torch.Generator(device=device)
        batches = split_with_mask(input, missing, batch_size)
        with module_mode(self):
            self.eval()
            try:
                for layer in layers:
                    layer.sampling = True
                    layer.generator = sampler
                samples = []
                for seed in seeds:
                    outputs = []
                    for batch, batch_mask in batches:
                        sampler.manual_seed(seed)
                        values = move_to_device(batch, self)
                        mask = None if batch_mask is None else batch_mask.to(values.device)
                        contributions = self(values, missing=mask).contributions
                        outputs.append(contributions.to(input.device))
                    samples.append(torch.cat(outputs))
                return torch.stack(samples)
            finally:
                for layer, (sampling, previous) in zip(layers, states, strict=True):
                    layer.sampling = sampling
                    layer.generator = previous
