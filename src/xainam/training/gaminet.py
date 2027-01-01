r"""Contain the staged training of GAMI-Net.

Reference: GAMI-Net: An Explainable Neural Network based on Generalized
Additive Models with Structured Interactions. Yang Z., Zhang A.,
Sudjianto A. Pattern Recognition, 2021. (
https://arxiv.org/pdf/2003.07132)
"""

from __future__ import annotations

__all__ = ["train_gaminet"]

from dataclasses import replace
from typing import TYPE_CHECKING, TypeVar

import torch
from coola.validation import (
    validate_finite,
    validate_ge,
    validate_in,
    validate_int,
    validate_isinstance,
)

from xainam.data import TableData, validate_table_data
from xainam.interactions import interaction_strength, select_pairs
from xainam.interactions.selection import HEREDITY
from xainam.models import AdditiveModel, Block
from xainam.penalties import MarginalClarityPenalty
from xainam.training.pruning import prune_terms
from xainam.utils.pairs import resolve_pairs
from xainam.utils.validation import validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch import nn

    from xainam.penalties import BasePenalty

_Module = TypeVar("_Module", bound="nn.Module")


def train_gaminet(
    build: Callable[[list[tuple[int, int]]], AdditiveModel],
    train: TableData,
    val: TableData,
    *,
    fit: Callable[[AdditiveModel, Sequence[BasePenalty]], None],
    max_pairs: int = 20,
    heredity: str = "weak",
    clarity_weight: float = 0.1,
    tolerance: float = 0.01,
    batch_size: int = 4096,
) -> AdditiveModel:
    r"""Train an additive model with the three stages of GAMI-Net.

    1. The main effects are trained, and the trivial ones are pruned
       with ``prune_terms``.
    2. The strongest pairs of the residuals that satisfy the heredity
       constraint are selected with FAST. A new model with these pairs
       is built and receives the main effects with ``copy_terms``. The
       pairs are trained with the marginal clarity penalty while the
       main effects are frozen, and the trivial ones are pruned.
    3. All the active terms are fine-tuned with the marginal clarity
       penalty.

    The pruning and the screening use the weights of the data, and
    ``fit`` receives the model only, so it must read them from its own
    data.

    The training
    loop is given by ``fit``, so any loop can be used; it must train the
    parameters that require a gradient. A pruned term stays in
    ``model.terms`` but is inactive. If no pair is selected, the second
    stage is skipped and the penalties of the third stage are zero.

    The models stay on the device and in the dtype that ``build`` gives
    them: the pruning moves each batch of features to their device, and
    the models scale the features before converting them to their dtype.

    In the second stage, only the blocks of the main effects are frozen:
    the ``bias`` of the model and its ``missing_effects``, which hold one
    row per term with a nullable feature, keep training. After this stage, ``requires_grad`` of
    each parameter is restored, so a parameter frozen by ``build`` stays
    frozen.

    ``build`` is given the pairs and returns a new model with these pairs
    after the main effects, for example
    ``lambda pairs: NAM(Schema.numeric(num_features), Regression(), pairs=pairs)`` or
    ``lambda pairs: NBM(Schema.numeric(num_features), Regression(), pairs=pairs)``. It
    decides the task, which gives the loss of the pruning. The main effects and the pairs must be in separate
    blocks. The second stage screens ``task.residuals``, so the
    survival tasks, which have none, are not supported.

    The arguments are checked before the first call of ``fit``.

    Args:
        build: A function that returns a new model with the given pairs.
            It is called with no pair, then with the selected ones.
        train: The training data, with at least two rows and the targets
            that the task needs, on any device.
        val: The validation data, used by the pruning, with targets.
        fit: A function that trains the model in place, given the model
            and the penalties to add to the loss of its task. It is called once per
            stage.
        max_pairs: The maximum number of pairs.
        heredity: ``'none'``, ``'weak'`` or ``'strong'``.
        clarity_weight: The weight of the marginal clarity penalty.
        tolerance: The relative tolerance on the validation loss of the
            pruning.
        batch_size: The number of rows evaluated at once.

    Returns:
        The trained model.

    Raises:
        TypeError: if the model is not an additive model, if ``train``
            or ``val`` is not a ``TableData``, if ``batch_size`` is not an
            integer, if the task has no residual, or if ``max_pairs`` is
            not an integer.
        ValueError: if ``batch_size`` is lower than 1,
            or if ``max_pairs`` is negative, if ``heredity`` is
            unknown, if ``clarity_weight`` or ``tolerance`` is negative
            or not finite, if ``train`` or ``val`` has no target or does
            not have the schema of the model, if ``train`` has less than
            two rows or ``val`` none, if ``build([])`` has a term of more
            than one feature, if ``build(pairs)`` lacks a pair or cannot
            receive the main effects, if the residuals have NaN or
            infinite values, or if the validation loss is not finite.

    Example:
        ```pycon
        >>> from xainam.data import Schema, TableData
        >>> import torch
        >>> from xainam.models import NAM
        >>> from xainam.tasks import Regression
        >>> from xainam.training import train_gaminet
        >>> x = torch.rand(32, 3, generator=torch.Generator().manual_seed(0))
        >>> y = x[:, :1] * x[:, 1:2]
        >>> def fit(model, penalties):
        ...     optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        ...     for _ in range(2):
        ...         optimizer.zero_grad()
        ...         output = model(x)
        ...         objective = model.task.loss(output.outputs, y).mean()
        ...         for penalty in penalties:
        ...             objective = objective + penalty(model, output.contributions)
        ...         objective.backward()
        ...         optimizer.step()
        ...
        >>> def build(pairs):
        ...     return NAM(Schema.numeric(3), Regression(), pairs=pairs, hidden_sizes=(8,))
        ...
        >>> data = TableData(Schema.numeric(3), x, y)
        >>> model = train_gaminet(build, data, data, fit=fit, max_pairs=1, heredity="none")
        >>> model.num_terms
        4

        ```
    """
    _validate_options(
        max_pairs=max_pairs,
        heredity=heredity,
        clarity_weight=clarity_weight,
        tolerance=tolerance,
        batch_size=batch_size,
    )
    # The pruning ranks the terms by their variance, which needs two samples.
    _validate_data(train, name="train", min_samples=2)
    _validate_data(val, name="val", min_samples=1)
    clarity = MarginalClarityPenalty(clarity_weight)

    def prune(model: AdditiveModel, candidates: Sequence[int]) -> None:
        r"""Prune some terms of the model with ``prune_terms``.

        Args:
            model: The model, changed in place.
            candidates: The indices of the terms that may be switched
                off.
        """
        prune_terms(
            model,
            train,
            val,
            candidates=candidates,
            tolerance=tolerance,
            batch_size=batch_size,
        )

    model = build([])
    validate_isinstance(model, AdditiveModel, name="model")
    validate_table_data(train, model.schema, name="train")
    validate_table_data(val, model.schema, name="val")
    if any(len(term) != 1 for term in model.terms):
        msg = f"Expected build([]) to return main effects only but received the terms {model.terms}"
        raise ValueError(msg)
    target = train.require_target(name="train")
    model.task.validate_target(target)
    model.task.validate_target(val.require_target(name="val"))
    # A task without residuals fails here, before any training. The outputs do not matter.
    model.task.residuals(
        target.new_ones((len(target), model.num_outputs), dtype=torch.float), target
    )
    fit(model, ())
    prune(model, range(model.num_terms))

    main_effects = {model.terms[i][0] for i in model.active_terms}
    candidates = resolve_pairs(model.num_features)
    outputs = model.compute_outputs(train, batch_size=batch_size)
    residuals = model.task.residuals(outputs, target.to(outputs.device))
    pairs = select_pairs(
        candidates,
        interaction_strength(train, residuals, pairs=candidates),
        num_pairs=max_pairs,
        main_effects=main_effects,
        heredity=heredity,
    )
    if pairs:
        pairs = [(pair[0], pair[1]) for pair in pairs]
        full = build(pairs)
        absent = [pair for pair in pairs if pair not in full.terms]
        if absent:
            msg = f"Expected build(pairs) to return a model with the pairs, but it lacks {absent}"
            raise ValueError(msg)
        # The pairs need what depends on the data. ``copy_terms`` then gives the scaling of
        # the first model, so ``fit`` would not initialize them.
        if model.initialized and not full.initialized:
            full.initialize(replace(train, target=None, contributions=None))
        full.copy_terms(model)
        model = full
        new_terms = [i for i, term in enumerate(model.terms) if term in pairs]
        main_blocks = [
            block
            for block in model.blocks
            if isinstance(block, Block) and all(len(term) == 1 for term in block.terms)
        ]
        _fit_frozen(fit, model, main_blocks, (clarity,))
        prune(model, new_terms)

    fit(model, (clarity,))
    return model


def _fit_frozen(
    fit: Callable[[_Module, Sequence[BasePenalty]], None],
    model: _Module,
    frozen: Sequence[nn.Module],
    penalties: Sequence[BasePenalty],
) -> None:
    r"""Train a model while some of its modules are frozen.

    ``requires_grad`` of each parameter is restored afterwards, even if
    ``fit`` raises.

    Args:
        fit: The function that trains the model in place.
        model: The model.
        frozen: The modules of the model whose parameters are frozen.
        penalties: The penalties given to ``fit``.
    """
    parameters = [parameter for module in frozen for parameter in module.parameters()]
    flags = [parameter.requires_grad for parameter in parameters]
    for parameter in parameters:
        parameter.requires_grad_(False)
    try:
        fit(model, penalties)
    finally:
        for parameter, flag in zip(parameters, flags, strict=True):
            parameter.requires_grad_(flag)


def _validate_options(
    *, max_pairs: int, heredity: str, clarity_weight: float, tolerance: float, batch_size: int
) -> None:
    r"""Validate the options of ``train_gaminet``.

    Args:
        max_pairs: The maximum number of pairs.
        heredity: The heredity constraint.
        clarity_weight: The weight of the marginal clarity penalty.
        tolerance: The relative tolerance of the pruning.
        batch_size: The number of rows evaluated at once.

    Raises:
        TypeError: if ``max_pairs`` or ``batch_size`` is not an integer.
        ValueError: if ``max_pairs`` is negative, if ``heredity`` is
            unknown, if ``clarity_weight`` or ``tolerance`` is negative
            or not finite, or if ``batch_size`` is lower than 1.
    """
    validate_int(max_pairs, name="max_pairs")
    validate_ge(max_pairs, 0, name="max_pairs")
    validate_in(heredity, HEREDITY, name="heredity")
    validate_finite(clarity_weight, name="clarity_weight")
    validate_ge(clarity_weight, 0.0, name="clarity_weight")
    validate_finite(tolerance, name="tolerance")
    validate_ge(tolerance, 0.0, name="tolerance")
    validate_positive_int(batch_size, name="batch_size")


def _validate_data(data: TableData, *, name: str, min_samples: int) -> None:
    r"""Validate the type, the targets and the number of rows of some
    data, before the model that reads them is built.

    Args:
        data: The data.
        name: The name of the argument.
        min_samples: The minimum number of rows.

    Raises:
        TypeError: if ``data`` is not a ``TableData``.
        ValueError: if it has no target or less than ``min_samples``
            rows.
    """
    validate_isinstance(data, TableData, name=name)
    if data.target is None or len(data) < min_samples:
        msg = (
            f"Expected {name} with targets and at least {min_samples} rows but received "
            f"{len(data)} rows and {'no target' if data.target is None else 'targets'}"
        )
        raise ValueError(msg)
