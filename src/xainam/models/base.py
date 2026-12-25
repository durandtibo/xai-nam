r"""Contain the base class of the additive models."""

from __future__ import annotations

__all__ = ["AdditiveOutput", "BaseAdditiveModel"]

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, NamedTuple

import torch
from coola.validation import validate_ge, validate_int, validate_lt
from torch import nn

from xainam.nn import TermDropout
from xainam.utils.mode import module_mode
from xainam.utils.validation import validate_features, validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence


class AdditiveOutput(NamedTuple):
    r"""Define the output of an additive model.

    Attributes:
        prediction: The intercept of the model plus the sum of the
            contributions, of shape ``(batch_size, num_outputs)``. It is
            the value on the scale of the link function: a logit for a
            binary classification.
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
    The value added to the sum is the ``intercept`` property, which is
    the ``bias`` parameter unless a model constrains it.

    The contributions are not centered: the explanations center them on
    the data they receive, so they always describe the current
    parameters.

    A term can be switched off with ``switch_off``, for example by a
    pruning step: its contribution is then a constant, its mean on the
    data.

    Missing values, encoded as NaN, are only supported after
    ``enable_missing_values``. A term with a missing feature then has a
    learned contribution instead of the output of its shape function.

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
        self.register_buffer("constants", torch.zeros(len(self.terms), num_outputs))
        self.register_buffer("active", torch.ones(len(self.terms), dtype=torch.bool))
        self.register_parameter("missing_values", None)
        self.register_buffer("term_features", None, persistent=False)
        self.missing_values: nn.Parameter | None
        self.term_features: torch.Tensor | None
        self.active: torch.Tensor
        self.constants: torch.Tensor

    @property
    def intercept(self) -> torch.Tensor:
        r"""The value added to the sum of the contributions, of shape
        ``(num_outputs,)``.

        It is ``bias``, unless the model constrains its intercept.
        """
        return self.bias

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
                the prediction is always ``intercept`` plus their sum.

        Raises:
            ValueError: if ``input`` does not have the shape
                ``(batch_size, num_features)``.
        """
        validate_features(input, self.num_features)
        contributions = self._compute_terms(input)
        contributions = torch.where(self.active.unsqueeze(-1), contributions, self.constants)
        contributions = self.term_dropout(contributions)
        return AdditiveOutput(self.intercept + contributions.sum(dim=1), contributions)

    def enable_missing_values(self) -> None:
        r"""Handle the missing values, encoded as NaN, with a learned
        contribution per term.

        The contribution of a term with at least one missing feature is
        then a parameter of the model, ``missing_values``, of shape
        ``(num_terms, num_outputs)``, initialized to zero. The shape
        functions only learn from the observed values. ``missing_values``
        is learned only if the training data have missing values.

        Call it before creating the optimizer, and before loading the
        ``state_dict`` of a model that handles missing values. It does
        nothing if it has already been called.

        Example:
            ```pycon
            >>> import torch
            >>> from xainam.models import NAM
            >>> model = NAM(num_features=2, hidden_sizes=(4,))
            >>> model.enable_missing_values()
            >>> output = model(torch.tensor([[float("nan"), 1.0]]))
            >>> output.contributions[0, 0]
            tensor([0.], grad_fn=<SelectBackward0>)

            ```
        """
        if self.missing_values is not None:
            return
        self.term_features = self._compute_term_features()
        self.missing_values = nn.Parameter(self.bias.new_zeros((self.num_terms, self.num_outputs)))

    def _compute_term_features(self) -> torch.Tensor:
        r"""Compute the features of each term.

        Returns:
            A boolean matrix of shape ``(num_terms, num_features)``, on
                the device of the model.
        """
        term_features = torch.zeros(self.num_terms, self.num_features, dtype=torch.bool)
        for i, term in enumerate(self.terms):
            term_features[i, list(term)] = True
        return term_features.to(self.bias.device)

    def compute_missing_contributions(self) -> torch.Tensor:
        r"""Compute the contribution of each term when one of its
        features is missing.

        Returns:
            The contributions, of shape ``(num_terms, num_outputs)``.

        Raises:
            RuntimeError: if the missing values are not enabled.
        """
        if self.missing_values is None:
            msg = "The missing values are not enabled: call enable_missing_values first"
            raise RuntimeError(msg)
        return self.missing_values

    def term_parameters(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        r"""Return the parameters that belong to a single term, for the
        penalties that act on whole terms.

        It is ``compute_term_parameters``, followed by the contribution
        of each term for missing values if they are enabled.

        Returns:
            Pairs of a parameter and the index of the term of each of its
                rows (first dimension). The parameters shared by terms
                are not listed. It is empty if the model has no parameter
                specific to each term.

        Example:
            ```pycon
            >>> from xainam.models import NAM
            >>> parameter, terms = NAM(num_features=2, hidden_sizes=(4,)).term_parameters()[0]
            >>> terms
            tensor([0, 1])

            ```
        """
        groups = list(self.compute_term_parameters())
        if groups and self.missing_values is not None:
            terms = torch.arange(self.num_terms, device=self.missing_values.device)
            groups.append((self.missing_values, terms))
        return groups

    def compute_term_parameters(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        r"""Return the parameters of the subnetworks that belong to a
        single term. A model whose terms have their own parameters
        overrides it.

        Returns:
            Pairs of a parameter and the index of the term of each of its
                rows. The base class returns an empty list: the model has
                no parameter specific to each term.
        """
        return []

    @property
    def active_terms(self) -> tuple[int, ...]:
        r"""The indices of the active terms, in increasing order."""
        return tuple(self.active.nonzero().flatten().tolist())

    @torch.no_grad()
    def switch_off(self, terms: Iterable[int], data: torch.Tensor) -> None:
        r"""Switch off terms: each one is replaced by a constant, the
        mean of its contribution on the data.

        The mean prediction on the data does not change, and nothing else
        is modified: the term keeps its parameters, and ``switch_on``
        restores it. Switching off a term again updates its constant.

        Args:
            terms: The indices of the terms in ``self.terms``.
            data: The features, usually those of the training data, of
                shape ``(num_samples, num_features)``.

        Raises:
            TypeError: if an index is not an integer.
            ValueError: if an index is out of range, or if ``data`` does
                not have the shape ``(num_samples, num_features)`` or has
                no sample.

        Example:
            ```pycon
            >>> import torch
            >>> from xainam.models import NAM
            >>> model = NAM(num_features=3, hidden_sizes=(4,))
            >>> data = torch.rand(10, 3, generator=torch.Generator().manual_seed(0))
            >>> model.switch_off([1], data)
            >>> model.active_terms
            (0, 2)

            ```
        """
        indices = self._validate_term_indices(terms)
        validate_features(data, self.num_features, min_samples=1)
        with module_mode(self):
            self.eval()
            means = self._compute_terms(data).mean(dim=0)
        self.constants[indices] = means[indices].to(self.constants)
        self.active[indices] = False

    def switch_on(self, terms: Iterable[int]) -> None:
        r"""Switch terms on again.

        Args:
            terms: The indices of the terms in ``self.terms``.

        Raises:
            TypeError: if an index is not an integer.
            ValueError: if an index is out of range.

        Example:
            ```pycon
            >>> import torch
            >>> from xainam.models import NAM
            >>> model = NAM(num_features=3, hidden_sizes=(4,))
            >>> model.switch_off([1], torch.zeros(2, 3))
            >>> model.switch_on([1])
            >>> model.active_terms
            (0, 1, 2)

            ```
        """
        self.active[self._validate_term_indices(terms)] = True

    def _validate_term_indices(self, terms: Iterable[int]) -> list[int]:
        r"""Validate indices of terms.

        Args:
            terms: The indices of terms.

        Returns:
            The indices, as a list.

        Raises:
            TypeError: if an index is not an integer.
            ValueError: if an index is out of range.
        """
        indices = list(terms)
        for index in indices:
            validate_int(index, name="term index")
            validate_ge(index, 0, name="term index")
            validate_lt(index, self.num_terms, name="term index")
        return indices

    def _extend_terms(self, terms: Sequence[Sequence[int]]) -> None:
        r"""Add terms after the existing ones, as active terms.

        Args:
            terms: The new terms, as sequences of feature indices.

        Raises:
            TypeError: if a feature index is not an integer.
            ValueError: if there is no term, if a term is empty or if a
                feature index is out of range.
        """
        new = _validate_terms(terms, self.num_features)
        self.terms = (*self.terms, *new)
        rows = self.constants.new_zeros((len(new), self.num_outputs))
        self.constants = torch.cat([self.constants, rows])
        self.active = torch.cat([self.active, self.active.new_ones(len(new))])
        if self.missing_values is not None:
            # A new parameter: an optimizer created before does not update it.
            self.missing_values = nn.Parameter(torch.cat([self.missing_values.detach(), rows]))
            self.term_features = self._compute_term_features()

    def _compute_terms(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Compute the contribution of each term, handling the missing
        values if they are enabled.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``.

        Returns:
            The contributions, of shape
                ``(batch_size, num_terms, num_outputs)``.
        """
        if self.term_features is None:
            return self.compute_contributions(input)
        missing = torch.isnan(input)
        # The shape functions must not see NaN, which would also make their gradients NaN.
        contributions = self.compute_contributions(torch.where(missing, 0.0, input))
        term_missing = (missing.unsqueeze(1) & self.term_features).any(dim=-1)
        return torch.where(
            term_missing.unsqueeze(-1), self.compute_missing_contributions(), contributions
        )

    def _rows(self, parameters: Iterable[torch.Tensor], terms: torch.Tensor) -> list:
        r"""Associate parameters with the terms of their rows.

        Args:
            parameters: The parameters, whose first dimension has one row
                per element of ``terms``.
            terms: The index of the term of each row.

        Returns:
            Pairs of a parameter and ``terms``, on the device of the
                parameter.
        """
        return [(parameter, terms.to(parameter.device)) for parameter in parameters]

    @abstractmethod
    def compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Compute the contribution of each term, without feature
        dropout.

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
