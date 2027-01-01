r"""Contain the DNAMite model.

Reference: DNAMite: Interpretable Calibrated Survival Analysis with
Discretized Additive Models. Van Ness M., Block B., Udell M. ML4H 2024.
(
https://arxiv.org/pdf/2411.05923)
"""

from __future__ import annotations

__all__ = ["DNAMite"]

from typing import TYPE_CHECKING

from coola.validation import validate_isinstance

from xainam.data import Schema
from xainam.models.additive import AdditiveModel
from xainam.models.blocks import FeatureTerms
from xainam.shapes import BinnedShapeModule
from xainam.tasks import Task
from xainam.utils.terms import main_effect_terms

if TYPE_CHECKING:
    from collections.abc import Sequence


class DNAMite(AdditiveModel):
    r"""Implement the DNAMite model: additive functions of discretized
    features, with embeddings smoothed over neighbouring bins.

    It can fit jagged functions, controls their smoothness with
    ``gamma``, and handles the missing values with a dedicated bin per
    feature, so it has no ``missing_values`` argument. Call
    ``initialize`` on the training data before training.

    Args:
        schema: The schema of the features.
        task: The task of the model, which gives the number of outputs.
        num_bins: The maximum number of bins of each feature.
        embedding_dim: The size of the embedding of a bin.
        hidden_sizes: The number of units of each hidden layer of the
            subnetworks.
        kernel_size: The number of neighbouring bins used on each side.
        gamma: The strength of the smoothing. ``0`` means no smoothing.
        term_dropout: The probability to drop a whole term during
            training.

    Raises:
        TypeError: if a size is not an integer.
        ValueError: if a size is lower than 1, if ``kernel_size`` is
            negative, if ``gamma`` is negative or not finite, or if
            ``term_dropout`` is not in ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> import torch
        >>> from xainam.models import DNAMite
        >>> from xainam.tasks import Regression
        >>> model = DNAMite(schema=Schema.numeric(8), task=Regression(), num_bins=16, embedding_dim=8)
        >>> data = torch.rand(100, 8, generator=torch.Generator().manual_seed(0))
        >>> model.initialize(data)
        >>> model(data).contributions.shape
        torch.Size([100, 8, 1])

        ```
    """

    def __init__(
        self,
        schema: Schema,
        task: Task,
        *,
        num_bins: int = 32,
        embedding_dim: int = 32,
        hidden_sizes: Sequence[int] = (32, 32),
        kernel_size: int = 3,
        gamma: float = 1.0,
        term_dropout: float = 0.0,
    ) -> None:
        validate_isinstance(schema, Schema, name="schema")
        num_features = len(schema)
        terms = main_effect_terms(num_features)
        validate_isinstance(task, Task, name="task")
        num_outputs = task.num_outputs
        shape_module = BinnedShapeModule(
            num_features,
            num_outputs,
            num_bins=num_bins,
            embedding_dim=embedding_dim,
            hidden_sizes=hidden_sizes,
            kernel_size=kernel_size,
            gamma=gamma,
        )
        super().__init__(
            schema,
            [FeatureTerms(terms, shape_module)],
            task,
            term_dropout=term_dropout,
        )
