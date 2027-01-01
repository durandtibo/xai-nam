r"""Contain the additive model made of blocks of terms."""

from __future__ import annotations

__all__ = ["AdditiveModel"]

from typing import TYPE_CHECKING, TypeVar

import torch
from coola.validation import validate_isinstance
from torch import nn

from xainam.data import Categorical, MinMaxScaler, Schema
from xainam.models.base import AdditiveOutput
from xainam.models.blocks import Block
from xainam.nn import TermDropout
from xainam.tasks import Task
from xainam.utils.device import move_to_device
from xainam.utils.missing import validate_features
from xainam.utils.mode import module_mode
from xainam.utils.state import save_config
from xainam.utils.validation import validate_feature_shape, validate_index, validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

_Block = TypeVar("_Block", bound=Block)


class AdditiveModel(nn.Module):
    r"""Implement an additive model made of blocks of terms.

    An additive model computes
    ``outputs = intercept + sum over terms S of f_S(x_S)``, where a
    term ``S`` is a tuple of feature indices. The model is made of blocks
    of terms, which compute the values of the ``f_S``; its terms are the
    terms of the blocks, in order. They are set at construction: no term
    can be added later, and two terms cannot have the same features. The
    model adds the rest, so a custom
    model only needs to build its blocks, without subclassing.

    The model holds its task, which gives the number of outputs, the
    loss that trains it and how its outputs are read: ``forward`` returns
    values on the link scale and ``predict`` the mean of the target. The
    task also constrains the values of the model: each contribution goes
    through ``task.activate``, and the value added to the sum, the
    ``intercept`` property, is ``task.activate_intercept`` of the ``bias``
    parameter. Both are the identity for most tasks.

    The model holds the schema of its features: their names, kinds,
    categories and whether they can be missing. The position of a
    feature in the schema is its column in the input.

    The model takes features in their raw units, and scales them to
    ``[-1, 1]`` with its ``scaler`` before the blocks. ``initialize`` fits
    the scaler, on the training data, and sets what else depends on the
    data. ``fit`` and ``fit_ridge`` call it for a model that is not
    initialized. Until then the scaling is the identity.

    The features are scaled in their own precision, then converted to
    the dtype of the model, so ``float64`` features with a large offset,
    such as times in seconds, keep it with a ``float32`` model. A
    ``float32`` tensor with a large offset has already lost its
    precision.

    The contributions are not centered: the explanations center them on
    the data they receive, so they always describe the current
    parameters.

    A term can be switched off with ``switch_off``, for example by a
    pruning step: its contribution is then a constant, its mean on the
    data.

    The ``state_dict`` stores the schema, the terms and the class of the
    task, so it only loads into a model with the same schema, the same
    terms, in the same order, and a task of the same class.

    A missing value is NaN, and only a nullable feature of the schema can
    have one. The blocks never see NaN: a term that reads a missing value
    of a nullable feature gives a learned constant of that term instead,
    the parameter ``missing_effects`` of shape
    ``(num_nullable_terms, num_outputs)``, in the order of ``terms`` and
    initialized to zero. It is ``None`` if no term reads a nullable
    feature. A NaN in a feature that is not nullable gives NaN to the
    terms that read it, and so to the prediction: ``forward`` does not
    read the values, and the methods that take data reject it.

    Args:
        schema: The schema of the features.
        blocks: The blocks of terms.
        task: The task of the model. It gives the number of outputs. It
            is a submodule of the model, so it moves with it and is saved
            in its ``state_dict``.
        term_dropout: The probability to drop a term during
            training.

    Raises:
        TypeError: if ``schema`` is not a ``Schema``, if a feature index
            is not an integer, if ``task`` is not a ``Task``, if a block is not a
            ``Block``.
        ValueError: if there is no
            term, if a term is empty or has a
            feature index out of range, if two terms have the same
            features, if a block has another number of outputs than the
            model, or if ``term_dropout`` is not in ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.data import Schema
        >>> from xainam.models import AdditiveModel, FeatureTerms
        >>> from xainam.shapes import MLPShapeModule, SplineShapeModule
        >>> from xainam.tasks import Regression
        >>> model = AdditiveModel(
        ...     schema=Schema.numeric(3),
        ...     blocks=[
        ...         FeatureTerms([(0,), (1,)], SplineShapeModule(2, 1)),
        ...         FeatureTerms([(0, 2)], MLPShapeModule(1, 2, 1, hidden_sizes=(4,))),
        ...     ],
        ...     task=Regression(),
        ... )
        >>> model.terms
        ((0,), (1,), (0, 2))
        >>> model(torch.zeros(5, 3)).contributions.shape
        torch.Size([5, 3, 1])

        ```
    """

    def __init__(
        self,
        schema: Schema,
        blocks: Iterable[Block],
        task: Task,
        *,
        term_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        blocks = list(blocks)
        validate_isinstance(schema, Schema, name="schema")
        num_features = len(schema)
        validate_isinstance(task, Task, name="task")
        num_outputs = task.num_outputs
        _validate_blocks(blocks, num_outputs)
        self.schema: Schema = schema
        self.num_features = num_features
        self.num_outputs = num_outputs
        self.terms = _validate_terms(
            [term for block in blocks for term in block.terms], num_features
        )
        self.task: Task = task
        self.term_dropout: TermDropout = TermDropout(term_dropout)
        self.scaler: MinMaxScaler = MinMaxScaler(num_features)
        self.bias: nn.Parameter = nn.Parameter(torch.zeros(num_outputs))
        self.register_buffer("constants", torch.zeros(len(self.terms), num_outputs))
        self.register_buffer("active", torch.ones(len(self.terms), dtype=torch.bool))
        self.active: torch.Tensor
        self.constants: torch.Tensor
        self.blocks: nn.ModuleList = nn.ModuleList(blocks)
        save_config(
            self,
            schema=_schema_config(schema),
            terms=self.terms,
            task=type(task).__qualname__,
        )
        self._add_missing_rule()

    @property
    def intercept(self) -> torch.Tensor:
        r"""The value added to the sum of the contributions, of shape
        ``(num_outputs,)``.

        It is ``bias``, unless the task constrains it (see
        ``Task.activate_intercept``).
        """
        return self.task.activate_intercept(self.bias)

    def structural_parameters(self) -> list[nn.Parameter]:
        r"""Return the intercept parameter, which is not a weight.

        Returns:
            ``bias``.
        """
        return [self.bias]

    @property
    def initialized(self) -> bool:
        r"""Indicate if ``initialize`` was called, which fits the
        ``scaler``. It is saved in the ``state_dict``.

        Example:
            ```pycon
            >>> from xainam.data import Schema
            >>> import torch
            >>> from xainam.models import NAM
            >>> from xainam.tasks import Regression
            >>> model = NAM(schema=Schema.numeric(2), task=Regression())
            >>> model.initialized
            False
            >>> model.initialize(torch.rand(8, 2, generator=torch.Generator().manual_seed(0)))
            >>> model.initialized
            True

            ```
        """
        return bool(self.scaler.fitted)

    @property
    def pairs(self) -> tuple[tuple[int, ...], ...]:
        r"""The terms of two features, in the order of ``terms``."""
        return tuple(term for term in self.terms if len(term) == 2)

    @property
    def num_terms(self) -> int:
        r"""The number of terms."""
        return len(self.terms)

    #: ``False`` for a model made of models, which handle the missing
    #: values themselves.
    _learns_missing_effects: bool = True

    def forward(
        self,
        input: torch.Tensor,  # noqa: A002
    ) -> AdditiveOutput:
        r"""Compute the outputs and the contributions of the terms.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``, NaN where a value is
                missing.

        Returns:
            The outputs, on the link scale, and the contributions.
                During training, the contributions are the ones after
                feature dropout, so the outputs are always
                ``intercept`` plus their sum.

        Raises:
            TypeError: if ``input`` is not floating point.
            ValueError: if ``input`` does not have the shape
                ``(batch_size, num_features)``.
        """
        validate_feature_shape(input, self.num_features)
        # The dtype has no data-dependent branch, so the check compiles.
        if not input.is_floating_point():
            msg = f"Expected floating point features but received {input.dtype}"
            raise TypeError(msg)
        contributions = self._compute_terms(self._scale(input), torch.isnan(input))
        contributions = torch.where(self.active.unsqueeze(-1), contributions, self.constants)
        contributions = self.term_dropout(contributions)
        return AdditiveOutput(self.intercept + contributions.sum(dim=1), contributions)

    def _scale(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Scale features with the ``scaler``, in their own precision,
        then convert them to the dtype and device of the model.

        Args:
            input: The features, in their raw units.

        Returns:
            The scaled features, those of the blocks.
        """
        # Two steps: the backward of one conversion of both fails from float64 to MPS.
        return self.scaler.scale(input).to(self.bias.dtype).to(self.bias.device)

    def activate_contributions(self, contributions: torch.Tensor) -> torch.Tensor:
        r"""Apply the activation of the task to the contributions.

        A model made of other models, whose contributions are already
        activated, overrides it.

        Args:
            contributions: The contributions, of shape
                ``(batch_size, num_terms, num_outputs)``.

        Returns:
            ``task.activate(contributions)``.

        Example:
            ```pycon
            >>> from xainam.data import Schema
            >>> import torch
            >>> from xainam.models import NAM
            >>> from xainam.tasks import Regression
            >>> model = NAM(schema=Schema.numeric(2), task=Regression())
            >>> model.activate_contributions(torch.ones(1, 2, 1)).shape
            torch.Size([1, 2, 1])

            ```
        """
        return self.task.activate(contributions)

    def transform_contributions(self, contributions: torch.Tensor) -> torch.Tensor:
        r"""Transform the contributions of the terms.

        It is the hook of a model in the computation of the
        contributions. It is applied after the activation of the task and
        before
        the switched-off terms and feature dropout. The base class
        returns the contributions unchanged.

        Args:
            contributions: The contributions, of shape
                ``(batch_size, num_terms, num_outputs)``.

        Returns:
            The contributions, of the same shape.

        Example:
            ```pycon
            >>> from xainam.data import Schema
            >>> import torch
            >>> from xainam.models import NAM
            >>> from xainam.tasks import Regression
            >>> NAM(schema=Schema.numeric(2), task=Regression()).transform_contributions(torch.ones(1, 2, 1)).shape
            torch.Size([1, 2, 1])

            ```
        """
        return contributions

    @torch.no_grad()
    def copy_terms(self, source: AdditiveModel) -> None:
        r"""Copy the terms of another model into the same terms of this
        model, for example to continue its training with more terms.

        Each block of ``source`` is copied into the block of this model
        that has the same terms and the same class: its parameters and
        buffers, including the shared ones. The ``scaler``, on which the
        weights depend, is copied if the one of ``source`` is fitted;
        otherwise this model keeps its own. The ``bias`` of the model,
        and the switched-off state, constant and missing effect of each
        copied term, are copied too. The other terms do not change.

        Args:
            source: The model to copy. It is not modified.

        Raises:
            ValueError: if the models do not have the same schema and
                number of outputs, if a block of ``source`` has no
                matching block in this model.
            RuntimeError: if two matching blocks do not have parameters
                of the same shapes, or read them differently, such as
                the categorical blocks of ``NATT`` with other numbers of
                categories.

        Example:
            ```pycon
            >>> from xainam.data import Schema
            >>> import torch
            >>> from xainam.models import NAM
            >>> from xainam.tasks import Regression
            >>> small = NAM(schema=Schema.numeric(3), task=Regression(), hidden_sizes=(4,))
            >>> large = NAM(schema=Schema.numeric(3), task=Regression(), pairs=[(0, 1)], hidden_sizes=(4,))
            >>> large.copy_terms(small)
            >>> x = torch.ones(2, 3)
            >>> bool(torch.equal(large(x).contributions[:, :3], small(x).contributions))
            True

            ```
        """
        if source.schema != self.schema:
            msg = f"Expected a model of the schema {self.schema} but received {source.schema}"
            raise ValueError(msg)
        if source.num_outputs != self.num_outputs:
            msg = (
                f"Expected a model with {self.num_outputs} outputs but received "
                f"{source.num_outputs}"
            )
            raise ValueError(msg)
        if type(source.task) is not type(self.task):
            msg = (
                f"Expected a model of the task {type(self.task).__qualname__} but received "
                f"{type(source.task).__qualname__}"
            )
            raise ValueError(msg)
        matches = self._match_blocks(source)
        for _, block, _, source_block in matches:
            block.load_state_dict(source_block.state_dict())
        rows = self._matching_terms(source)
        indices = [index for index, _ in rows]
        source_indices = [index for _, index in rows]
        if source.scaler.fitted:
            self.scaler.load_state_dict(source.scaler.state_dict())
        if source.task.initialized:
            self.task.load_state_dict(source.task.state_dict())
        self.bias.copy_(source.bias)
        self.constants[indices] = source.constants[source_indices].to(self.constants)
        self.active[indices] = source.active[source_indices].to(self.active.device)
        if source.missing_effects is not None and self.missing_effects is not None:
            values = self._compute_missing_contributions()
            values[indices] = source._compute_missing_contributions()[source_indices].to(values)
            self.missing_effects.copy_(values[self.replaced_terms])

    def _match_blocks(self, source: AdditiveModel) -> list[tuple[int, Block, int, Block]]:
        r"""Find the block of this model that matches each block of
        another model.

        Args:
            source: The other model.

        Returns:
            For each block of ``source``, the index of the first term and
                the matching block of this model, then the same for the
                block of ``source``.

        Raises:
            ValueError: if a block of ``source`` has no block with the
                same terms and class in this model.
        """
        available = {}
        offset = 0
        for block in self._blocks():
            available.setdefault((type(block), block.terms), (offset, block))
            offset += len(block.terms)
        matches = []
        source_offset = 0
        for source_block in source._blocks():
            key = (type(source_block), source_block.terms)
            if key not in available:
                msg = f"The model has no block matching the terms {source_block.terms}"
                raise ValueError(msg)
            matches.append((*available.pop(key), source_offset, source_block))
            source_offset += len(source_block.terms)
        return matches

    def _matching_terms(self, source: AdditiveModel) -> list[tuple[int, int]]:
        r"""Pair the indices of the terms of this model with those of the
        same terms of another model.

        Args:
            source: The other model.

        Returns:
            For each term of ``source``, its index in this model and its
                index in ``source``.

        Raises:
            ValueError: if a block of ``source`` has no matching block in
                this model.
        """
        return [
            (offset + i, source_offset + i)
            for offset, _, source_offset, source_block in self._match_blocks(source)
            for i in range(len(source_block.terms))
        ]

    @torch.no_grad()
    def initialize(
        self,
        features: torch.Tensor,
        target: torch.Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        r"""Fit the ``scaler`` and set what else depends on the data, such
        as bins, knots or thresholds, from the scaled features.

        ``fit`` and ``fit_ridge`` call it for a model that is not
        ``initialized``. Call it before training in your own loop. It
        can only be called once: fitting the scaling again would change
        the function that a trained model computes. A new fit is a new
        model.

        Args:
            features: The features, usually those of the training data,
                of shape ``(num_samples, num_features)``, on any device.
                They are scaled in their dtype, promoted to at least
                ``float32``.
            target: The targets of the features. The task is
                initialized from them, and the intercept starts at the
                value that it computes, unless ``bias`` does not require
                a gradient. ``None`` leaves both as they are.
            generator: The random number generator, for the models that
                draw from the data (``NODEGAM``). ``None`` uses the
                global generator of the device of the model.

        Raises:
            RuntimeError: if the model is already ``initialized``. It is
                not modified.
            ValueError: if ``features`` does not have the shape
                ``(num_samples, num_features)`` or has no sample, if a
                feature has no observed value or an infinite one, or if a
                feature that is not nullable has a NaN.

        Example:
            ```pycon
            >>> from xainam.data import Schema
            >>> import torch
            >>> from xainam.models import SplineNAM
            >>> from xainam.tasks import Regression
            >>> model = SplineNAM(schema=Schema.numeric(2), task=Regression())
            >>> model.initialize(torch.rand(20, 2, generator=torch.Generator().manual_seed(0)))

            ```
        """
        if self.initialized:
            msg = (
                f"The {type(self).__qualname__} is already initialized: build a new model to fit "
                "it on other data"
            )
            raise RuntimeError(msg)
        validate_feature_shape(features, self.num_features, min_samples=1)
        validate_features(features, nullable=self.schema.nullable)
        # The task goes first: if it rejects the targets, the model is left as it was.
        bias = None if target is None else self._initialize_task(features, target)
        features = move_to_device(features, self)
        features = features.to(torch.promote_types(features.dtype, torch.float32))
        self.scaler.fit(features)
        # At least float32: the quantiles of the data are not defined in half precision.
        features = self.scaler.scale(features).to(
            self.bias.device, torch.promote_types(self.bias.dtype, torch.float32)
        )
        observed = ~torch.isnan(features)
        features = torch.where(observed, features, 0.0)
        for block in self._blocks():
            block.initialize(features, observed, generator=generator)
        # A frozen bias was set on purpose.
        if bias is not None and self.bias.requires_grad:
            self.bias.copy_(bias)

    def _initialize_task(self, features: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        r"""Initialize the task from the training targets.

        Args:
            features: The training features.
            target: The training targets.

        Returns:
            The initial value of ``bias``, on the device of the model.

        Raises:
            ValueError: if the task rejects the targets, or if their
                number is not that of the rows of ``features``.
        """
        self.task.validate_target(target)
        if len(target) != len(features):
            msg = f"Expected {len(features)} targets but received {len(target)}"
            raise ValueError(msg)
        return self.task.initialize(target.to(self.bias.device))

    def _add_missing_rule(self) -> None:
        r"""Compute the columns that each term reads and add the parameter
        of the contributions of the terms with a nullable feature."""
        order = max(len(term) for term in self.terms)
        # A term of a lower order repeats its first feature, which changes nothing.
        columns = [list(term) + [term[0]] * (order - len(term)) for term in self.terms]
        nullable = torch.zeros(self.num_features, dtype=torch.bool)
        nullable[list(self.schema.nullable)] = True
        term_columns = torch.tensor(columns)
        replaced = nullable[term_columns].any(dim=1).nonzero().flatten()
        if not self._learns_missing_effects:
            replaced = replaced[:0]
        for name, value in (
            ("term_columns", term_columns),
            ("nullable_columns", nullable),
            ("replaced_terms", replaced),
        ):
            self.register_buffer(name, value.to(self.bias.device), persistent=False)
        self.term_columns: torch.Tensor
        self.nullable_columns: torch.Tensor
        self.replaced_terms: torch.Tensor
        self.register_parameter("missing_effects", None)
        self.missing_effects: nn.Parameter | None
        if len(replaced):
            self.missing_effects = nn.Parameter(
                self.bias.new_zeros((len(replaced), self.num_outputs))
            )

    def _compute_missing_contributions(self) -> torch.Tensor:
        r"""Compute the contribution of each term when one of its
        nullable features is missing.

        Returns:
            The contributions, of shape ``(num_terms, num_outputs)``,
                zero for the terms without a learned effect.
        """
        values = self.bias.new_zeros((self.num_terms, self.num_outputs))
        if self.missing_effects is None:
            return values
        return values.index_copy(0, self.replaced_terms, self.missing_effects)

    def _apply_missing_rule(
        self, contributions: torch.Tensor, missing: torch.Tensor
    ) -> torch.Tensor:
        r"""Replace the contributions of the terms that read a missing
        value.

        A term that reads a missing value of a nullable feature gets its
        learned constant. A term that reads a missing value of another
        feature gets NaN. The values are not read, so this works in
        ``forward``.

        Args:
            contributions: The contributions of the blocks, of shape
                ``(batch_size, num_terms, num_outputs)``.
            missing: The mask of the missing values, of shape
                ``(batch_size, num_features)``, on the device of the
                model.

        Returns:
            The contributions, of the same shape.
        """
        missing = missing[:, self.term_columns]
        nullable = self.nullable_columns[self.term_columns]
        if self.missing_effects is not None:
            contributions = torch.where(
                (missing & nullable).any(dim=-1, keepdim=True),
                self._compute_missing_contributions(),
                contributions,
            )
        return torch.where(
            (missing & ~nullable).any(dim=-1, keepdim=True), torch.nan, contributions
        )

    def _block_values(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Return the values given to the blocks: the scaled features,
        with ``0`` in place of the missing values.

        A shape function must not see NaN, which would also make its
        gradients NaN.

        Args:
            input: The scaled features, NaN where a value is missing.

        Returns:
            The values, finite.
        """
        return torch.where(torch.isnan(input), 0.0, input)

    def weights(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        r"""Return the weights that belong to a single term, for the
        penalties that act on whole terms.

        They are the ``weights`` of the blocks, with the indices
        of the terms of the model, followed by the effects of the missing
        values, for the terms that have one.

        Returns:
            Pairs of a parameter and the index of the term of each of its
                rows (first dimension). The parameters shared by terms
                are not listed. It is empty if the model has no parameter
                specific to each term.

        Example:
            ```pycon
            >>> from xainam.data import Schema
            >>> from xainam.models import NAM
            >>> from xainam.tasks import Regression
            >>> parameter, terms = NAM(schema=Schema.numeric(2), task=Regression(), hidden_sizes=(4,)).weights()[0]
            >>> terms
            tensor([0, 1])

            ```
        """
        groups = []
        offset = 0
        for block in self._blocks():
            groups += [(parameter, terms + offset) for parameter, terms in block.weights()]
            offset += len(block.terms)
        if groups and self.missing_effects is not None:
            groups.append((self.missing_effects, self.replaced_terms))
        return groups

    def roughness(self) -> torch.Tensor:
        r"""Compute the roughness of the shape function of each term.

        Returns:
            The ``roughness`` of the blocks, of shape ``(num_terms,)``.

        Example:
            ```pycon
            >>> from xainam.data import Schema
            >>> from xainam.models import NAM
            >>> from xainam.tasks import Regression
            >>> NAM(schema=Schema.numeric(2), task=Regression(), hidden_sizes=(4,)).roughness()
            tensor([0., 0.])

            ```
        """
        return torch.cat([block.roughness().to(self.bias) for block in self._blocks()])

    def kl(self) -> torch.Tensor:
        r"""Compute the Kullback-Leibler divergence of the variational
        weights from their prior.

        Returns:
            The sum of the ``kl`` of the blocks, a scalar.

        Example:
            ```pycon
            >>> from xainam.data import Schema
            >>> from xainam.models import NAM
            >>> from xainam.tasks import Regression
            >>> NAM(schema=Schema.numeric(2), task=Regression(), hidden_sizes=(4,)).kl()
            tensor(0.)

            ```
        """
        return sum((block.kl().to(self.bias) for block in self._blocks()), self.bias.new_zeros(()))

    def gates(self) -> torch.Tensor | None:
        r"""Return the gate of each term.

        Returns:
            ``None``: a model has no gate unless it overrides this
                method, as ``GrandSlamin`` does.

        Example:
            ```pycon
            >>> from xainam.data import Schema
            >>> from xainam.models import NAM
            >>> from xainam.tasks import Regression
            >>> print(NAM(schema=Schema.numeric(2), task=Regression(), hidden_sizes=(4,)).gates())
            None

            ```
        """
        return None

    @property
    def active_terms(self) -> tuple[int, ...]:
        r"""The indices of the active terms, in increasing order."""
        return tuple(self.active.nonzero().flatten().tolist())

    @torch.no_grad()
    def compute_contributions(
        self,
        features: torch.Tensor,
        *,
        batch_size: int = 4096,
    ) -> torch.Tensor:
        r"""Compute the contributions on some data, a batch of rows at a
        time, so the memory of the evaluation does not grow with the
        number of rows.

        The model is evaluated without dropout and without gradients, and
        its mode is restored. Each batch is moved to the device of the
        model, so the data can stay on another device.

        Args:
            features: The features, of shape
                ``(num_samples, num_features)``.
            batch_size: The number of rows evaluated at once.

        Returns:
            The contributions, of shape
                ``(num_samples, num_terms, num_outputs)``, on the device
                of ``features``.

        Raises:
            TypeError: if ``batch_size`` is not an integer, or if
                ``features`` is not floating point.
            ValueError: if ``batch_size`` is lower than 1, if
                ``features`` does not have the shape
                ``(num_samples, num_features)``, or if
                a feature that is not nullable has a NaN.

        Example:
            ```pycon
            >>> from xainam.data import Schema
            >>> import torch
            >>> from xainam.models import NAM
            >>> from xainam.tasks import Regression
            >>> model = NAM(schema=Schema.numeric(3), task=Regression())
            >>> model.compute_contributions(torch.zeros(5, 3), batch_size=2).shape
            torch.Size([5, 3, 1])

            ```
        """
        return self._evaluate_batches(
            features, lambda output: output.contributions, batch_size=batch_size
        )

    @torch.no_grad()
    def predict(
        self,
        features: torch.Tensor,
        *,
        batch_size: int = 4096,
    ) -> torch.Tensor:
        r"""Predict a dataset, a batch of rows at a time.

        The model is evaluated without dropout and without gradients,
        and its mode is restored, so it can be called at any time. Each
        batch is moved to the device of the model, so the data can stay
        on another device.

        The predictions are those of the task, ``task.predict``: the mean
        of the target in its own units, for example probabilities for a
        classification. ``compute_outputs`` gives the values on the link
        scale.

        Args:
            features: The features, of shape
                ``(num_samples, num_features)``.
            batch_size: The number of rows evaluated at once.

        Returns:
            The predictions, of shape ``(num_samples, num_outputs)``, in
                the dtype of the model, on the device of ``features``.

        Raises:
            TypeError: if ``batch_size`` is not an integer, or if
                ``features`` is not floating point.
            ValueError: if ``batch_size`` is lower than 1, if
                ``features`` does not have the shape
                ``(num_samples, num_features)``, or if
                a feature that is not nullable has a NaN.

        Example:
            ```pycon
            >>> from xainam.data import Schema
            >>> import torch
            >>> from xainam.models import NAM
            >>> from xainam.tasks import Regression
            >>> model = NAM(schema=Schema.numeric(3), task=Regression(), dropout=0.5)
            >>> model.predict(torch.zeros(5, 3), batch_size=2).shape
            torch.Size([5, 1])
            >>> model.training
            True

            ```
        """
        return self._evaluate_batches(
            features,
            lambda output: self.task.predict(output.outputs),
            batch_size=batch_size,
        )

    @torch.no_grad()
    def compute_outputs(
        self,
        features: torch.Tensor,
        *,
        batch_size: int = 4096,
    ) -> torch.Tensor:
        r"""Compute the outputs on the link scale of a dataset, a batch
        of rows at a time.

        It takes the same arguments as ``compute_contributions``, raises
        the same errors and evaluates the model in the same way.

        Args:
            features: The features, of shape
                ``(num_samples, num_features)``.
            batch_size: The number of rows evaluated at once.

        Returns:
            The outputs, of shape ``(num_samples, num_outputs)``: the
                intercept plus the contributions.

        Example:
            ```pycon
            >>> from xainam.data import Schema
            >>> import torch
            >>> from xainam.models import NAM
            >>> from xainam.tasks import Binary
            >>> model = NAM(schema=Schema.numeric(3), task=Binary())
            >>> model.compute_outputs(torch.zeros(5, 3)).shape
            torch.Size([5, 1])

            ```
        """
        return self._evaluate_batches(
            features, lambda output: output.outputs, batch_size=batch_size
        )

    def _evaluate_batches(
        self,
        features: torch.Tensor,
        select: Callable[[AdditiveOutput], torch.Tensor],
        *,
        batch_size: int,
    ) -> torch.Tensor:
        r"""Evaluate the model on some data in evaluation mode, a batch of
        rows at a time, and restore its mode.

        Args:
            features: The features, of shape
                ``(num_samples, num_features)``.
            select: The function that returns the values to keep of the
                output of a batch, with one row per sample.
            batch_size: The number of rows evaluated at once.

        Returns:
            The values of all the rows, on the device of ``features``.

        Raises:
            TypeError: if ``batch_size`` is not an integer, or if
                ``features`` is not floating point.
            ValueError: if ``batch_size`` is lower than 1, if
                ``features`` does not have the shape
                ``(num_samples, num_features)``, or if a mask does not
                match its features or is not handled by the model.
        """
        validate_positive_int(batch_size, name="batch_size")
        validate_feature_shape(features, self.num_features)
        validate_features(features, nullable=self.schema.nullable)
        with module_mode(self):
            self.eval()
            return torch.cat(
                [
                    select(self(move_to_device(batch, self))).to(features.device)
                    for batch in features.split(batch_size)
                ]
            )

    @torch.no_grad()
    def compute_mean_contributions(
        self,
        features: torch.Tensor,
        *,
        batch_size: int = 4096,
    ) -> torch.Tensor:
        r"""Compute the mean contribution of each term over some data.

        The model is evaluated as by ``compute_contributions``, but only
        the running sum of the batches is kept. Subtracting these means
        from the contributions centers them on the data.

        Args:
            features: The features, of shape
                ``(num_samples >= 1, num_features)``.
            batch_size: The number of rows evaluated at once.

        Returns:
            The means, of shape ``(num_terms, num_outputs)``, in the
                dtype of the contributions promoted to at least
                ``float32``, on the device of ``features``.

        Raises:
            TypeError: if ``batch_size`` is not an integer, or if
                ``features`` is not floating point.
            ValueError: if ``batch_size`` is lower than 1, if
                ``features`` does not have the shape
                ``(num_samples >= 1, num_features)``, if a mask does not
                match its features (see ``validate_features``), or is
                given to a model that does not handle the missing values.

        Example:
            ```pycon
            >>> from xainam.data import Schema
            >>> import torch
            >>> from xainam.models import NAM
            >>> from xainam.tasks import Regression
            >>> NAM(schema=Schema.numeric(3), task=Regression()).compute_mean_contributions(torch.zeros(5, 3)).shape
            torch.Size([3, 1])

            ```
        """
        validate_positive_int(batch_size, name="batch_size")
        validate_feature_shape(features, self.num_features, min_samples=1)
        validate_features(features, nullable=self.schema.nullable)
        with module_mode(self):
            self.eval()
            return self._compute_mean(
                lambda values: self(values).contributions, features, batch_size=batch_size
            )

    def _compute_mean(
        self,
        compute: Callable[[torch.Tensor], torch.Tensor],
        features: torch.Tensor,
        *,
        batch_size: int,
    ) -> torch.Tensor:
        r"""Average over the rows of some data the values that a function
        computes a batch at a time.

        Args:
            compute: The function. It receives a batch, on the device of
                the model if it can hold its dtype, and returns
                values of shape ``(batch_size, num_terms, num_outputs)``.
            features: The features, of shape
                ``(num_samples >= 1, num_features)``.
            batch_size: The number of rows evaluated at once.

        Returns:
            The means, of shape ``(num_terms, num_outputs)``, in the
                dtype of the values promoted to at least ``float32``, on
                the device of ``features``.
        """
        sums = (
            self._sum_rows(compute(move_to_device(batch, self)).to(features.device))
            for batch in features.split(batch_size)
        )
        total = next(sums)
        for summed in sums:
            total += summed
        return total / len(features)

    @staticmethod
    def _sum_rows(values: torch.Tensor) -> torch.Tensor:
        r"""Sum the values of a batch over its rows, in at least
        ``float32``.

        Args:
            values: The values, of shape ``(batch_size, *shape)``.

        Returns:
            The sums, of shape ``shape``.
        """
        return values.to(torch.promote_types(values.dtype, torch.float32)).sum(dim=0)

    @torch.no_grad()
    def switch_off(
        self,
        terms: Iterable[int],
        features: torch.Tensor,
        *,
        batch_size: int = 4096,
    ) -> None:
        r"""Switch off terms: each one is replaced by a constant, the
        mean of its contribution on the data.

        The mean prediction on the data does not change, and nothing else
        is modified: the term keeps its parameters, and ``switch_on``
        restores it. Switching off a term again updates its constant.

        Args:
            terms: The indices of the terms in ``self.terms``.
            features: The features, usually those of the training data, of
                shape ``(num_samples, num_features)``, on any device.
            batch_size: The number of rows evaluated at once.

        Raises:
            TypeError: if ``batch_size`` is not an integer,
                or if an index is not an integer.
            ValueError: if ``batch_size`` is lower than 1,
                or if an index is out of range, or if ``features`` does
                not have the shape ``(num_samples, num_features)`` or has
                no sample.

        Example:
            ```pycon
            >>> from xainam.data import Schema
            >>> import torch
            >>> from xainam.models import NAM
            >>> from xainam.tasks import Regression
            >>> model = NAM(schema=Schema.numeric(3), task=Regression(), hidden_sizes=(4,))
            >>> data = torch.rand(10, 3, generator=torch.Generator().manual_seed(0))
            >>> model.switch_off([1], data)
            >>> model.active_terms
            (0, 2)

            ```
        """
        indices = self._validate_term_indices(terms)
        validate_feature_shape(features, self.num_features, min_samples=1)
        validate_positive_int(batch_size, name="batch_size")
        validate_features(features, nullable=self.schema.nullable)
        with module_mode(self):
            self.eval()
            means = self._compute_mean(self._compute_raw_terms, features, batch_size=batch_size)
        self.constants[indices] = means[indices].to(self.constants)
        self.active[indices] = False

    def _compute_raw_terms(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Compute the contributions of the terms before the switched-off
        terms are replaced by their constants.

        Args:
            input: The features, on the device of the model.

        Returns:
            The contributions.
        """
        return self._compute_terms(self._scale(input), torch.isnan(input))

    def switch_on(self, terms: Iterable[int]) -> None:
        r"""Switch terms on again.

        Args:
            terms: The indices of the terms in ``self.terms``.

        Raises:
            TypeError: if an index is not an integer.
            ValueError: if an index is out of range.

        Example:
            ```pycon
            >>> from xainam.data import Schema
            >>> import torch
            >>> from xainam.models import NAM
            >>> from xainam.tasks import Regression
            >>> model = NAM(schema=Schema.numeric(3), task=Regression(), hidden_sizes=(4,))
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
            validate_index(index, self.num_terms, name="term index")
        return indices

    def _compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Compute the contribution of each term with its block.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``.

        Returns:
            The contributions of the blocks, of shape
                ``(batch_size, num_terms, num_outputs)``.

        Raises:
            ValueError: if the blocks do not return one contribution per
                term and output.
        """
        contributions = torch.cat([block(input) for block in self._blocks()], dim=1)
        if contributions.shape[1:] != (self.num_terms, self.num_outputs):
            msg = (
                f"Expected contributions of shape (batch_size, {self.num_terms}, "
                f"{self.num_outputs}) but the blocks returned {tuple(contributions.shape)}"
            )
            raise ValueError(msg)
        return contributions

    def _blocks(self) -> list[Block]:
        r"""Return the blocks, with their type.

        Returns:
            The blocks.
        """
        return [block for block in self.blocks if isinstance(block, Block)]

    def _find_block(self, cls: type[_Block]) -> _Block:
        r"""Return the first block of a class, for the models that read
        one of their blocks.

        Args:
            cls: The class of the block.

        Returns:
            The first block that is an instance of ``cls``.

        Raises:
            StopIteration: if the model has no block of this class.
        """
        return next(block for block in self._blocks() if isinstance(block, cls))

    def _compute_terms(self, input: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Compute the contribution of each term: the outputs of the
        blocks, with the rule of the missing values, then activated and
        transformed by ``transform_contributions``.

        Args:
            input: The scaled features, of shape
                ``(batch_size, num_features)``, NaN where a value is
                missing.
            missing: The mask of the missing values of the input of the
                model, of the same shape.

        Returns:
            The contributions, of shape
                ``(batch_size, num_terms, num_outputs)``.
        """
        contributions = self._compute_contributions(self._block_values(input))
        # After the blocks: with this before them, ``inductor`` fails to compile the training of
        # the spline models when warnings are errors.
        # The input of a model that does not scale it can be on another device than the model.
        contributions = self._apply_missing_rule(
            contributions, missing.to(self.term_columns.device)
        )
        return self.transform_contributions(self.activate_contributions(contributions))


def _schema_config(schema: Schema) -> list[list[object]]:
    r"""Describe a schema with JSON types, for the ``state_dict``.

    Args:
        schema: The schema.

    Returns:
        For each feature, its name, whether it can be missing and its
            categories, ``None`` for a numerical feature.
    """
    return [
        [
            feature.name,
            feature.nullable,
            list(feature.categories) if isinstance(feature, Categorical) else None,
        ]
        for feature in schema
    ]


def _validate_blocks(blocks: Sequence[Block], num_outputs: int) -> None:
    r"""Validate the types and the numbers of outputs of the blocks.

    Args:
        blocks: The blocks of a model.
        num_outputs: The number of outputs of the model.

    Raises:
        TypeError: if a block is not a ``Block``.
        ValueError: if a block has another number of outputs than the
            model.
    """
    for block in blocks:
        validate_isinstance(block, Block, name="block")
        if block.num_outputs is not None and block.num_outputs != num_outputs:
            msg = (
                f"Expected blocks with {num_outputs} outputs but the block of the terms "
                f"{block.terms} has {block.num_outputs}"
            )
            raise ValueError(msg)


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
        ValueError: if there is no term, if a term is empty, if a
            feature index is out of range, or if two terms have the same
            features.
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
            validate_index(index, num_features, name="feature index")
    seen = set()
    for term in result:
        features = tuple(sorted(term))
        if features in seen:
            msg = f"The features of the term {term} already have a term"
            raise ValueError(msg)
        seen.add(features)
    return result
