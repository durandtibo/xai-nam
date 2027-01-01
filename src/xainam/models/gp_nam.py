r"""Contain the Gaussian process Neural Additive Model.

Reference: Gaussian Process Neural Additive Models. Zhang W., Barr B.,
Paisley J. AAAI 2024. (
https://arxiv.org/pdf/2402.12518)
"""

from __future__ import annotations

__all__ = ["GPNAM"]

from typing import TYPE_CHECKING

from xainam.data import Schema
from xainam.models.additive import AdditiveModel
from xainam.models.blocks import FeatureTerms
from xainam.shapes import FourierShapeModule
from xainam.tasks import Task
from xainam.utils.terms import main_effect_terms
from xainam.utils.validation import validate_feature_shape

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch
from coola.validation import validate_isinstance


class GPNAM(AdditiveModel):
    r"""Implement the Gaussian process NAM: each shape function is a
    Gaussian process approximated with random Fourier features.

    The model is linear in its parameters, so its training is convex.
    For a regression, ``xainam.training.fit_ridge`` computes the solution
    in closed form; it can also be trained by gradient descent like the other models.

    Args:
        schema: The schema of the features.
        task: The task of the model, which gives the number of outputs.
        num_frequencies: The number of Fourier features of each feature.
        kernel_width: The width of the RBF kernel, one value or one per
            feature.
        term_dropout: The probability to drop a whole term during
            training.
        missing_values: If ``True``, the model handles the missing
            values, marked by ``missing``, with a learned contribution per
            term.

    Raises:
        TypeError: if a size is not an integer, or if ``missing_values``
            is not a ``bool``.
        ValueError: if a size is lower than 1, if a kernel width is not
            finite and strictly positive or their number is not
            ``num_features``, or if ``term_dropout`` is not in
            ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> import torch
        >>> from xainam.models import GPNAM
        >>> from xainam.tasks import Regression
        >>> model = GPNAM(schema=Schema.numeric(8), task=Regression())
        >>> model(torch.zeros(5, 8)).contributions.shape
        torch.Size([5, 8, 1])

        ```
    """

    def __init__(
        self,
        schema: Schema,
        task: Task,
        *,
        num_frequencies: int = 100,
        kernel_width: float | Sequence[float] = 1.0,
        term_dropout: float = 0.0,
        missing_values: bool = False,
    ) -> None:
        validate_isinstance(schema, Schema, name="schema")
        num_features = len(schema)
        terms = main_effect_terms(num_features)
        validate_isinstance(task, Task, name="task")
        num_outputs = task.num_outputs
        shape_module = FourierShapeModule(
            num_features,
            num_outputs,
            num_frequencies=num_frequencies,
            kernel_width=kernel_width,
        )
        super().__init__(
            schema,
            [FeatureTerms(terms, shape_module)],
            task,
            term_dropout=term_dropout,
            missing_values=missing_values,
        )

    def compute_linear_features(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Compute the Fourier features of each term, in which the model
        is linear.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``.

        Returns:
            The Fourier features, of shape
                ``(batch_size, num_terms, num_frequencies)``.

        Raises:
            ValueError: if ``input`` does not have the shape
                ``(batch_size, num_features)``.

        Example:
            ```pycon
            >>> from xainam.data import Schema
            >>> import torch
            >>> from xainam.models import GPNAM
            >>> from xainam.tasks import Regression
            >>> model = GPNAM(schema=Schema.numeric(3), task=Regression(), num_frequencies=20)
            >>> model.compute_linear_features(torch.zeros(5, 3)).shape
            torch.Size([5, 3, 20])

            ```
        """
        validate_feature_shape(input, self.num_features)
        return self._fourier_module().compute_features(self._scale(input).unsqueeze(-1))

    def linear_weight(self) -> torch.nn.Parameter:
        r"""Return the weights of the Fourier features.

        Returns:
            The parameter, of shape
                ``(num_terms, num_frequencies, num_outputs)``.

        Example:
            ```pycon
            >>> from xainam.data import Schema
            >>> from xainam.models import GPNAM
            >>> from xainam.tasks import Regression
            >>> GPNAM(schema=Schema.numeric(3), task=Regression(), num_frequencies=20).linear_weight().shape
            torch.Size([3, 20, 1])

            ```
        """
        return self._fourier_module().weight

    def _fourier_module(self) -> FourierShapeModule:
        r"""Return the module that computes the functions of the terms.

        Returns:
            The shape module of the block of the model.
        """
        return next(
            module
            for module in self._find_block(FeatureTerms).children()
            if isinstance(module, FourierShapeModule)
        )
