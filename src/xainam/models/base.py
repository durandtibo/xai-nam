r"""Contain the base class of the additive models."""

from __future__ import annotations

__all__ = ["AdditiveOutput", "BaseAdditiveModel"]

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, NamedTuple

import torch
from coola.validation import validate_ge, validate_int, validate_lt
from torch import nn

from xainam.nn import TermDropout
from xainam.utils.validation import validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Sequence


class AdditiveOutput(NamedTuple):
    r"""Define the output of an additive model.

    Attributes:
        prediction: The bias plus the sum of the contributions, of
            shape ``(batch_size, num_outputs)``. It is the value on the
            scale of the link function: a logit for a binary
            classification.
        contributions: The contribution of each term, of shape
            ``(batch_size, num_terms, num_outputs)``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import AdditiveOutput
        >>> output = AdditiveOutput(torch.zeros(2, 1), torch.zeros(2, 3, 1))
        >>> output.prediction.shape
        torch.Size([2, 1])

        ```
    """

    prediction: torch.Tensor
    contributions: torch.Tensor


class BaseAdditiveModel(nn.Module, ABC):
    r"""Define the base class of the additive models.

    An additive model computes
    ``prediction = bias + sum over terms S of f_S(x_S)``, where a term
    ``S`` is a tuple of feature indices. A child class implements
    ``compute_contributions``, which returns the value of each ``f_S``.

    After training, ``center`` moves the mean of each term into the bias,
    so that each term has a zero mean on the training data. The
    predictions do not change. Explanations require a centered model.
    Center the model again if it is trained further.

    Args:
        num_features: The number of input features.
        terms: The terms of the model, as tuples of feature indices.
        num_outputs: The number of outputs.
        feature_dropout: The probability to drop a term during
            training.

    Raises:
        TypeError: if ``num_features``, ``num_outputs`` or a feature
            index is not an integer.
        ValueError: if ``num_features`` or ``num_outputs`` is lower
            than 1, if ``terms`` is empty, if a term is empty or has a
            feature index out of range, or if ``feature_dropout`` is not
            in ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> from xainam.models import NAM
        >>> model = NAM(num_features=3, hidden_sizes=(4,))
        >>> model.terms
        ((0,), (1,), (2,))

        ```
    """

    def __init__(
        self,
        num_features: int,
        terms: Sequence[Sequence[int]],
        num_outputs: int = 1,
        *,
        feature_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        validate_positive_int(num_features, name="num_features")
        validate_positive_int(num_outputs, name="num_outputs")
        self.num_features = num_features
        self.num_outputs = num_outputs
        self.terms = _validate_terms(terms, num_features)
        self.term_dropout: TermDropout = TermDropout(feature_dropout)
        self.bias: nn.Parameter = nn.Parameter(torch.zeros(num_outputs))
        self.register_buffer("offsets", torch.zeros(len(self.terms), num_outputs))
        self.register_buffer("centered", torch.tensor(False))
        self.offsets: torch.Tensor
        self.centered: torch.Tensor

    @property
    def num_terms(self) -> int:
        r"""The number of terms."""
        return len(self.terms)

    def forward(self, input: torch.Tensor) -> AdditiveOutput:  # noqa: A002
        r"""Compute the prediction and the contributions of the terms.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``.

        Returns:
            The prediction and the contributions. During training, the
                contributions are the ones after feature dropout, so
                the prediction is always ``bias`` plus their sum.

        Raises:
            ValueError: if ``input`` does not have the shape
                ``(batch_size, num_features)``.
        """
        self._validate_features(input)
        contributions = self.term_dropout(self.compute_contributions(input) - self.offsets)
        return AdditiveOutput(self.bias + contributions.sum(dim=1), contributions)

    @property
    def is_centered(self) -> bool:
        r"""Indicate if ``center`` has been called."""
        return bool(self.centered)

    @torch.no_grad()
    def center(self, data: torch.Tensor) -> None:
        r"""Center each term on the data, without changing the
        predictions.

        The mean contribution of each term on ``data`` (computed without
        dropout) is subtracted from the term and added to the bias. The
        whole ``data`` is processed in one batch.

        Args:
            data: The features, usually those of the training data, of
                shape ``(num_samples, num_features)``.

        Raises:
            ValueError: if ``data`` does not have the shape
                ``(num_samples, num_features)`` or has no sample.
        """
        self._validate_features(data)
        if data.shape[0] == 0:
            msg = "Cannot center a model on data without samples"
            raise ValueError(msg)
        training = self.training
        self.eval()
        offsets = self.compute_contributions(data).mean(dim=0)
        self.train(training)
        self.bias.add_((offsets - self.offsets).sum(dim=0))
        self.offsets.copy_(offsets)
        self.centered.fill_(True)

    def _validate_features(self, input: torch.Tensor) -> None:  # noqa: A002
        r"""Validate the shape of the features.

        Args:
            input: The features.

        Raises:
            ValueError: if ``input`` does not have the shape
                ``(batch_size, num_features)``.
        """
        if input.ndim != 2 or input.shape[1] != self.num_features:
            msg = (
                f"Expected an input of shape (batch_size, {self.num_features}) "
                f"but received {tuple(input.shape)}"
            )
            raise ValueError(msg)

    @abstractmethod
    def compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Compute the contribution of each term, without feature
        dropout and without centering.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``.

        Returns:
            The contributions, of shape
                ``(batch_size, num_terms, num_outputs)``.
        """


def _validate_terms(
    terms: Sequence[Sequence[int]], num_features: int
) -> tuple[tuple[int, ...], ...]:
    r"""Validate the terms of a model and convert them to tuples.

    Args:
        terms: The terms, as sequences of feature indices.
        num_features: The number of features.

    Returns:
        The terms as tuples.

    Raises:
        TypeError: if a feature index is not an integer.
        ValueError: if there is no term, if a term is empty or if a
            feature index is out of range.
    """
    result = tuple(tuple(term) for term in terms)
    if not result:
        msg = "A model needs at least one term"
        raise ValueError(msg)
    for term in result:
        if not term:
            msg = "A term needs at least one feature index"
            raise ValueError(msg)
        for index in term:
            validate_int(index, name="feature index")
            validate_ge(index, 0, name="feature index")
            validate_lt(index, num_features, name="feature index")
    return result
