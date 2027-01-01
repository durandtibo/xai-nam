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
from xainam.utils.missing import (
    apply_missing_mask,
    call_with_mask,
    split_with_mask,
    validate_features,
)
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

    Missing values are only supported with ``missing_values=True``, or
    by blocks that handle them. A term with a missing feature then has a
    learned contribution instead of the output of its shape function,
    unless its block handles the missing values itself.

    The values that are missing in an input are marked with the
    ``missing`` argument of ``forward``, a ``bool`` mask of the shape of
    the input. It is the only source of missingness: a NaN that is not
    marked is an error, which the model does not raise (it does not read
    the values) but propagates: the contributions of the terms that use
    the value, and so the prediction, are NaN. Do not confuse it with the ``missing_values`` argument of
    the constructor: ``missing_values`` says whether the model *learns*
    an effect of missingness, and ``missing`` says *which* values of an
    input are missing. ``missing`` is only accepted by a model that
    handles missing values (see ``handles_missing``).

    Args:
        schema: The schema of the features.
        blocks: The blocks of terms.
        task: The task of the model. It gives the number of outputs. It
            is a submodule of the model, so it moves with it and is saved
            in its ``state_dict``.
        term_dropout: The probability to drop a term during
            training.
        missing_values: If ``True``, the model handles the missing
            values, marked by ``missing``, with a learned contribution per
            term whose block does not handle them: the parameter
            ``missing_values`` of shape
            ``(num_replaced_terms, num_outputs)``, in the order of
            ``terms``, initialized to zero.

    Raises:
        TypeError: if ``schema`` is not a ``Schema``, if a feature index
            is not an integer, if ``task`` is not a ``Task``, if a block is not a
            ``Block``,
            or if ``missing_values`` is not a ``bool``.
        ValueError: if there is no
            term, if a term is empty or has a
            feature index out of range, if two terms have the same
            features, if a block has another number of outputs than the
            model, or if ``term_dropout`` is not in ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - ``missing``: ``(batch_size, num_features)``, optional.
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
        missing_values: bool = False,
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
        self.register_parameter("missing_values", None)
        self.missing_values: nn.Parameter | None
        self.active: torch.Tensor
        self.constants: torch.Tensor
        self.blocks: nn.ModuleList = nn.ModuleList(blocks)
        save_config(
            self,
            schema=_schema_config(schema),
            terms=self.terms,
            task=type(task).__qualname__,
        )
        self.register_buffer("term_features", self._compute_term_features(), persistent=False)
        self.term_features: torch.Tensor
        handled = [block.handles_missing for block in blocks for _ in block.terms]
        self.register_buffer("handled_terms", torch.tensor(handled), persistent=False)
        self.handled_terms: torch.Tensor
        validate_isinstance(missing_values, bool, name="missing_values")
        if missing_values:
            self._add_missing_values()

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

    @property
    def handles_missing(self) -> bool:
        r"""Indicate if the model handles the missing values: it was built
        with ``missing_values=True``, or all its blocks handle them.

        It only reads the configuration of the model.

        Example:
            ```pycon
            >>> from xainam.data import Schema
            >>> from xainam.models import NAM, DNAMite
            >>> from xainam.tasks import Regression
            >>> NAM(schema=Schema.numeric(2), task=Regression()).handles_missing
            False
            >>> NAM(schema=Schema.numeric(2), task=Regression(), missing_values=True).handles_missing
            True
            >>> DNAMite(schema=Schema.numeric(2), task=Regression()).handles_missing
            True

            ```
        """
        return self.missing_values is not None or all(
            block.handles_missing for block in self._blocks()
        )

    def forward(
        self,
        input: torch.Tensor,  # noqa: A002
        *,
        missing: torch.Tensor | None = None,
    ) -> AdditiveOutput:
        r"""Compute the outputs and the contributions of the terms.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``.
            missing: The mask of the missing values, of the shape of
                ``input`` and type ``bool``, where ``True`` means
                missing. The values of ``input`` at these positions are
                ignored. ``None`` marks no value. A NaN that is not
                marked gives NaN contributions to the terms of its
                feature.

        Returns:
            The outputs, on the link scale, and the contributions.
                During training, the contributions are the ones after
                feature dropout, so the outputs are always
                ``intercept`` plus their sum.

        Raises:
            TypeError: if ``input`` is not floating point.
            ValueError: if ``input`` does not have the shape
                ``(batch_size, num_features)``, if ``missing`` does not
                have the shape of ``input`` or the type ``bool``, or if
                ``missing`` is given and the model does not handle the
                missing values.
        """
        validate_feature_shape(input, self.num_features)
        # The dtype has no data-dependent branch, so the check compiles.
        if not input.is_floating_point():
            msg = f"Expected floating point features but received {input.dtype}"
            raise TypeError(msg)
        if missing is not None:
            input = self._apply_missing(input, missing)  # noqa: A001
        contributions = self._compute_terms(self._scale(input), missing=missing)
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

    def _validate_handles_missing(self) -> None:
        r"""Validate that the model handles the missing values.

        Raises:
            ValueError: if it does not.
        """
        if not self.handles_missing:
            raise self._missing_values_error()

    def _missing_values_error(self) -> ValueError:
        r"""Return the error of a mask given to a model that does not
        handle the missing values.

        Returns:
            The error, to raise.
        """
        msg = (
            f"The {type(self).__qualname__} does not handle missing values: build it with "
            "missing_values=True, or do not give a mask"
        )
        return ValueError(msg)

    def _apply_missing(self, input: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Write NaN at the missing values of an input of the model.

        Args:
            input: The features.
            missing: The mask of the missing values.

        Returns:
            The features, with NaN where ``missing`` is ``True``.

        Raises:
            ValueError: if the model does not handle the missing values,
                or if ``missing`` does not have the shape of ``input`` or
                the type ``bool``.
        """
        self._validate_handles_missing()
        return apply_missing_mask(input, missing)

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
        and the switched-off state, constant and missing value of each
        copied term, are copied too. The other terms do not change.

        Args:
            source: The model to copy. It is not modified.

        Raises:
            ValueError: if the models do not have the same schema and
                number of outputs, if a block of ``source`` has no
                matching block in this model, or if only ``source``
                handles the missing values.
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
        if source.missing_values is not None and self.missing_values is None:
            msg = "The source model handles the missing values but this model does not"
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
        if source.missing_values is not None and self.missing_values is not None:
            values = self._compute_missing_contributions()
            values[indices] = source._compute_missing_contributions()[source_indices].to(values)
            self.missing_values.copy_(values[self.replaced_terms])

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
        missing: torch.Tensor | None = None,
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
            missing: The mask of the missing values, of the shape of
                ``features``, so that the bins, knots and thresholds are
                set from the observed values only. ``features`` must be
                NaN exactly where it is ``True``. ``None`` means that
                there is no missing value.

        Raises:
            RuntimeError: if the model is already ``initialized``. It is
                not modified.
            ValueError: if ``features`` does not have the shape
                ``(num_samples, num_features)`` or has no sample, if a
                feature has no observed value, if ``features`` has NaN values
                that ``missing`` does not mark, if ``missing`` does not
                have the shape of ``features`` or the type ``bool``, or
                if ``features`` is not NaN exactly where it is ``True``.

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
        validate_features(features, missing)
        # The task goes first: if it rejects the targets, the model is left as it was.
        bias = None if target is None else self._initialize_task(features, target)
        features = move_to_device(features, self)
        features = features.to(torch.promote_types(features.dtype, torch.float32))
        self.scaler.fit(features, missing=None if missing is None else missing.to(features.device))
        # At least float32: the quantiles of the data are not defined in half precision.
        features = self.scaler.scale(features).to(
            self.bias.device, torch.promote_types(self.bias.dtype, torch.float32)
        )
        for block in self._blocks():
            block.initialize(features, generator=generator)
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

    def _add_missing_values(self) -> None:
        r"""Add the parameter of the contributions of the terms whose
        features are missing, one row per term that the engine
        replaces."""
        replaced = (~self.handled_terms).nonzero().flatten().to(self.bias.device)
        self.register_buffer("replaced_terms", replaced, persistent=False)
        self.replaced_terms: torch.Tensor
        self.missing_values = nn.Parameter(self.bias.new_zeros((len(replaced), self.num_outputs)))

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

    def _compute_missing_contributions(self) -> torch.Tensor:
        r"""Compute the contribution of each term when one of its
        features is missing.

        Returns:
            The contributions, of shape ``(num_terms, num_outputs)``,
                zero for the terms whose block handles the missing
                values.

        Raises:
            RuntimeError: if the missing values are not enabled.
        """
        if self.missing_values is None:
            msg = "The missing values are not enabled: build the model with missing_values=True"
            raise RuntimeError(msg)
        values = self.missing_values.new_zeros((self.num_terms, self.num_outputs))
        return values.index_copy(0, self.replaced_terms, self.missing_values)

    def weights(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        r"""Return the weights that belong to a single term, for the
        penalties that act on whole terms.

        They are the ``weights`` of the blocks, with the indices
        of the terms of the model, followed by the contributions for
        missing values if they are enabled, for the terms that they
        replace.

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
        if groups and self.missing_values is not None and len(self.missing_values):
            groups.append((self.missing_values, self.replaced_terms))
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
        missing: torch.Tensor | None = None,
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
            missing: The mask of the missing values of ``features``, of
                the same shape and type ``bool``. ``features`` must be NaN
                exactly where it is ``True``. ``None`` gives no mask.

        Returns:
            The contributions, of shape
                ``(num_samples, num_terms, num_outputs)``, on the device
                of ``features``.

        Raises:
            TypeError: if ``batch_size`` is not an integer, or if
                ``features`` is not floating point.
            ValueError: if ``batch_size`` is lower than 1, if
                ``features`` does not have the shape
                ``(num_samples, num_features)``, if a mask does not match
                its features (see ``validate_features``), or is given to
                a model that does not handle the missing values.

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
            features, lambda output: output.contributions, batch_size=batch_size, missing=missing
        )

    @torch.no_grad()
    def predict(
        self,
        features: torch.Tensor,
        *,
        batch_size: int = 4096,
        missing: torch.Tensor | None = None,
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
            missing: The mask of the missing values of ``features``, of
                the same shape and type ``bool``. ``features`` must be NaN
                exactly where it is ``True``. ``None`` gives no mask.

        Returns:
            The predictions, of shape ``(num_samples, num_outputs)``, in
                the dtype of the model, on the device of ``features``.

        Raises:
            TypeError: if ``batch_size`` is not an integer, or if
                ``features`` is not floating point.
            ValueError: if ``batch_size`` is lower than 1, if
                ``features`` does not have the shape
                ``(num_samples, num_features)``, if a mask does not match
                its features (see ``validate_features``), or is given to
                a model that does not handle the missing values.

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
            missing=missing,
        )

    @torch.no_grad()
    def compute_outputs(
        self,
        features: torch.Tensor,
        *,
        batch_size: int = 4096,
        missing: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""Compute the outputs on the link scale of a dataset, a batch
        of rows at a time.

        It takes the same arguments as ``compute_contributions``, raises
        the same errors and evaluates the model in the same way.

        Args:
            features: The features, of shape
                ``(num_samples, num_features)``.
            batch_size: The number of rows evaluated at once.
            missing: The mask of the missing values of ``features``.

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
            features, lambda output: output.outputs, batch_size=batch_size, missing=missing
        )

    def _evaluate_batches(
        self,
        features: torch.Tensor,
        select: Callable[[AdditiveOutput], torch.Tensor],
        *,
        batch_size: int,
        missing: torch.Tensor | None,
    ) -> torch.Tensor:
        r"""Evaluate the model on some data in evaluation mode, a batch of
        rows at a time, and restore its mode.

        Args:
            features: The features, of shape
                ``(num_samples, num_features)``.
            select: The function that returns the values to keep of the
                output of a batch, with one row per sample.
            batch_size: The number of rows evaluated at once.
            missing: The mask of the missing values of ``features``.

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
        validate_features(features, missing)
        with module_mode(self):
            self.eval()
            return torch.cat(
                [
                    select(call_with_mask(self, move_to_device(batch, self), mask)).to(
                        features.device
                    )
                    for batch, mask in split_with_mask(features, missing, batch_size)
                ]
            )

    @torch.no_grad()
    def compute_mean_contributions(
        self,
        features: torch.Tensor,
        *,
        batch_size: int = 4096,
        missing: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""Compute the mean contribution of each term over some data.

        The model is evaluated as by ``compute_contributions``, but only
        the running sum of the batches is kept. Subtracting these means
        from the contributions centers them on the data.

        Args:
            features: The features, of shape
                ``(num_samples >= 1, num_features)``.
            batch_size: The number of rows evaluated at once.
            missing: The mask of the missing values of ``features``, of
                the same shape and type ``bool``. ``features`` must be NaN
                exactly where it is ``True``. ``None`` gives no mask.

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
        validate_features(features, missing)
        with module_mode(self):
            self.eval()
            return self._compute_mean(
                lambda values, mask: call_with_mask(self, values, mask).contributions,
                features,
                batch_size=batch_size,
                missing=missing,
            )

    def _compute_mean(
        self,
        compute: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor],
        features: torch.Tensor,
        *,
        batch_size: int,
        missing: torch.Tensor | None,
    ) -> torch.Tensor:
        r"""Average over the rows of some data the values that a function
        computes a batch at a time.

        Args:
            compute: The function. It receives a batch, on the device of
                the model if it can hold its dtype, and its mask or ``None``, and returns
                values of shape ``(batch_size, num_terms, num_outputs)``.
            features: The features, of shape
                ``(num_samples >= 1, num_features)``.
            batch_size: The number of rows evaluated at once.
            missing: The mask of the missing values of ``features``.

        Returns:
            The means, of shape ``(num_terms, num_outputs)``, in the
                dtype of the values promoted to at least ``float32``, on
                the device of ``features``.
        """
        sums = (
            self._sum_rows(compute(move_to_device(batch, self), mask).to(features.device))
            for batch, mask in split_with_mask(features, missing, batch_size)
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
        missing: torch.Tensor | None = None,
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
            missing: The mask of the missing values of ``features``, of the
                same shape and type ``bool``. ``features`` must be NaN exactly
                where it is ``True``. ``None`` gives no mask.

        Raises:
            TypeError: if ``batch_size`` is not an integer,
                or if an index is not an integer.
            ValueError: if ``batch_size`` is lower than 1,
                or if an index is out of range, or if ``features`` does
                not have the shape ``(num_samples, num_features)`` or has
                no sample.
            ValueError: if a mask does not match its features (see
                ``validate_features``), or is given to a model that does
                not handle the missing values.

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
        validate_features(features, missing)
        with module_mode(self):
            self.eval()
            means = self._compute_mean(
                self._compute_raw_terms, features, batch_size=batch_size, missing=missing
            )
        self.constants[indices] = means[indices].to(self.constants)
        self.active[indices] = False

    def _compute_raw_terms(
        self,
        input: torch.Tensor,  # noqa: A002
        missing: torch.Tensor | None,
    ) -> torch.Tensor:
        r"""Compute the contributions of the terms before the switched-off
        terms are replaced by their constants.

        Args:
            input: The features, on the device of the model.
            missing: The mask of the missing values, on any device, or
                ``None``.

        Returns:
            The contributions.

        Raises:
            ValueError: if a mask is given to a model that does not
                handle the missing values.
        """
        if missing is not None:
            missing = missing.to(input.device)
            input = self._apply_missing(input, missing)  # noqa: A001
        return self._compute_terms(self._scale(input), missing=missing)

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
        filled = input
        if self.missing_values is not None:
            # A shape function must not see NaN, which would also make its gradients NaN.
            filled = torch.where(torch.isnan(input), 0.0, input)
        contributions = torch.cat(
            [block(input if block.handles_missing else filled) for block in self._blocks()], dim=1
        )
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

    def _compute_terms(
        self,
        input: torch.Tensor,  # noqa: A002
        *,
        missing: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""Compute the contribution of each term: the outputs of the
        blocks, with the missing values if they are enabled, transformed
        by ``transform_contributions``.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``, with NaN at the missing
                values.
            missing: The mask of the missing values, or ``None`` if there
                is none. The terms of a NaN that it does not mark are
                NaN.

        Returns:
            The contributions, of shape
                ``(batch_size, num_terms, num_outputs)``.
        """
        contributions = self._compute_contributions(input)
        # After the blocks: with this before them, ``inductor`` fails to compile the training of
        # the spline models when warnings are errors.
        # The input of a model that does not scale it can be on another device than the model.
        nan = torch.isnan(input).to(self.term_features.device)
        invalid = nan if missing is None else nan & ~missing.to(nan.device)
        if self.missing_values is not None:
            term_missing = (nan.unsqueeze(1) & self.term_features).any(dim=-1)
            contributions = torch.where(
                (term_missing & ~self.handled_terms).unsqueeze(-1),
                self._compute_missing_contributions(),
                contributions,
            )
        invalid_terms = (invalid.unsqueeze(1) & self.term_features).any(dim=-1)
        contributions = torch.where(invalid_terms.unsqueeze(-1), torch.nan, contributions)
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
