r"""Contain the staged training of GAMI-Net.

Reference: GAMI-Net: An Explainable Neural Network based on Generalized
Additive Models with Structured Interactions. Yang Z., Zhang A.,
Sudjianto A. Pattern Recognition, 2021. (
https://arxiv.org/pdf/2003.07132)
"""

from __future__ import annotations

__all__ = ["train_gaminet"]

from typing import TYPE_CHECKING, TypeVar

import torch
from coola.validation import (
    validate_finite,
    validate_ge,
    validate_in,
    validate_int,
    validate_isinstance,
)

from xainam.interactions import interaction_strength, select_pairs
from xainam.interactions.selection import HEREDITY
from xainam.models import AdditiveModel, TermBlock
from xainam.penalties import MarginalClarityPenalty
from xainam.training.pruning import prune_terms
from xainam.utils.capabilities import HasMean, require_capability
from xainam.utils.missing import validate_features
from xainam.utils.mode import module_mode
from xainam.utils.pairs import resolve_pairs
from xainam.utils.validation import validate_feature_shape, validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch import nn

    from xainam.losses import BaseLoss
    from xainam.penalties import BasePenalty

_Module = TypeVar("_Module", bound="nn.Module")


def train_gaminet(
    build: Callable[[list[tuple[int, int]]], AdditiveModel],
    features: torch.Tensor,
    target: torch.Tensor,
    val_features: torch.Tensor,
    val_target: torch.Tensor,
    *,
    fit: Callable[[AdditiveModel, Sequence[BasePenalty]], None],
    loss: BaseLoss,
    max_pairs: int = 20,
    heredity: str = "weak",
    clarity_weight: float = 0.1,
    tolerance: float = 0.01,
    batch_size: int = 4096,
    missing: torch.Tensor | None = None,
    val_missing: torch.Tensor | None = None,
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

    The training
    loop is given by ``fit``, so any loop can be used; it must train the
    parameters that require a gradient. A pruned term stays in
    ``model.terms`` but is inactive. If no pair is selected, the second
    stage is skipped and the penalties of the third stage are zero.

    The models stay on the device and in the dtype that ``build`` gives
    them: the features are converted to their dtype, and each batch is
    moved to their device by the pruning.

    In the second stage, only the blocks of the main effects are frozen:
    the ``bias`` of the model and its ``missing_values``, which hold one
    row per term, keep training. After this stage, ``requires_grad`` of
    each parameter is restored, so a parameter frozen by ``build`` stays
    frozen.

    ``build`` is given the pairs and returns a new model with these pairs
    after the main effects, for example
    ``lambda pairs: NAM(num_features, pairs=pairs)`` or
    ``lambda pairs: NBM(num_features, pairs=pairs)``. It decides the
    number of outputs, which must suit the loss: ``EviNAM`` for the
    evidential losses. The main effects and the pairs must be in separate
    blocks. The second stage screens the residuals, ``target - loss.compute_mean``, so the
    survival losses, which have none, are not supported.

    The arguments are checked before the first call of ``fit``.

    Args:
        build: A function that returns a new model with the given pairs.
            It is called with no pair, then with the selected ones.
        features: The training features, of shape
            ``(num_samples, num_features)``, on any device.
        target: The training targets, of shape
            ``(num_samples, num_outputs)``.
        val_features: The validation features, used by the pruning.
        val_target: The validation targets.
        fit: A function that trains the model in place, given the model
            and the penalties to add to the loss. It is called once per
            stage.
        loss: The loss of the predictions, used by the pruning and to
            compute the mean of the predictions.
        max_pairs: The maximum number of pairs.
        heredity: ``'none'``, ``'weak'`` or ``'strong'``.
        clarity_weight: The weight of the marginal clarity penalty.
        tolerance: The relative tolerance on the validation loss of the
            pruning.
        batch_size: The number of rows evaluated at once.
        missing: The mask of the missing values of ``features``, of the
            same shape and type ``bool``. ``features`` must be NaN exactly
            where it is ``True``. ``None`` gives no mask.
        val_missing: The mask of the missing values of ``val_features``, of the
            same shape and type ``bool``. ``val_features`` must be NaN exactly
            where it is ``True``. ``None`` gives no mask.

    Returns:
        The trained model.

    Raises:
        TypeError: if the model is not an additive model,
            or if ``batch_size`` is not an integer,
            or if ``loss`` has no ``compute_mean``, or if ``max_pairs`` is
            not an integer.
        ValueError: if ``batch_size`` is lower than 1,
            or if ``max_pairs`` is negative, if ``heredity`` is
            unknown, if ``clarity_weight`` or ``tolerance`` is negative
            or not finite, if ``features`` and ``target`` are not
            matrices with the same number (at least 2) of samples, if
            ``val_features`` and ``val_target`` are not matrices with the
            same non-zero number of samples, if the features do not have
            the number of features of the model, if ``build([])`` has a term of more
            than one feature, if ``build(pairs)`` lacks a pair or cannot
            receive the main effects, if the features or the residuals
            have NaN or infinite values, or if the validation loss is
            not finite.
        ValueError: if a mask does not match its features (see
            ``validate_features``), or is given to a model that does
            not handle the missing values.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.losses import MSELoss
        >>> from xainam.models import NAM
        >>> from xainam.training import train_gaminet
        >>> x = torch.rand(32, 3, generator=torch.Generator().manual_seed(0))
        >>> y = x[:, :1] * x[:, 1:2]
        >>> def fit(model, penalties):
        ...     optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        ...     for _ in range(2):
        ...         optimizer.zero_grad()
        ...         output = model(x)
        ...         objective = MSELoss()(output.prediction, y)
        ...         for penalty in penalties:
        ...             objective = objective + penalty(model, output.contributions)
        ...         objective.backward()
        ...         optimizer.step()
        ...
        >>> def build(pairs):
        ...     return NAM(3, pairs=pairs, hidden_sizes=(8,))
        ...
        >>> model = train_gaminet(
        ...     build, x, y, x, y, fit=fit, loss=MSELoss(), max_pairs=1, heredity="none"
        ... )
        >>> model.num_terms
        4

        ```
    """
    mean_loss = require_capability(loss, HasMean)
    _validate_options(
        max_pairs=max_pairs,
        heredity=heredity,
        clarity_weight=clarity_weight,
        tolerance=tolerance,
        batch_size=batch_size,
    )
    # The pruning ranks the terms by their variance, which needs two samples.
    _validate_data(features, target, min_samples=2)
    _validate_data(val_features, val_target, min_samples=1)
    validate_features(features, missing)
    validate_features(val_features, val_missing)
    loss.validate_target(target)
    loss.validate_target(val_target)
    num_features = features.shape[1]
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
            features,
            val_features,
            val_target,
            loss=loss,
            candidates=candidates,
            tolerance=tolerance,
            batch_size=batch_size,
            missing=missing,
            val_missing=val_missing,
        )

    model = build([])
    validate_isinstance(model, AdditiveModel, name="model")
    validate_feature_shape(features, model.num_features)
    validate_feature_shape(val_features, model.num_features)
    # The data follow the dtype of the model, the model is never moved.
    dtype = model.bias.dtype
    features = features.to(dtype)
    val_features = val_features.to(dtype)
    if any(len(term) != 1 for term in model.terms):
        msg = f"Expected build([]) to return main effects only but received the terms {model.terms}"
        raise ValueError(msg)
    fit(model, ())
    prune(model, range(model.num_terms))

    main_effects = {model.terms[i][0] for i in model.active_terms}
    candidates = resolve_pairs(num_features)
    contributions = model.compute_contributions(features, batch_size=batch_size, missing=missing)
    with torch.no_grad(), module_mode(model):
        model.eval()
        prediction = model.intercept.to(contributions.device) + contributions.sum(dim=1)
        residuals = target.to(prediction.device) - mean_loss.compute_mean(prediction)
    pairs = select_pairs(
        candidates,
        interaction_strength(features, residuals, pairs=candidates, missing=missing),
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
            full.initialize(features, missing=missing)
        full.copy_terms(model)
        model = full
        new_terms = [i for i, term in enumerate(model.terms) if term in pairs]
        main_blocks = [
            block
            for block in model.blocks
            if isinstance(block, TermBlock) and all(len(term) == 1 for term in block.terms)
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


def _validate_data(features: torch.Tensor, target: torch.Tensor, *, min_samples: int) -> None:
    r"""Validate the shapes of a set of features and of its targets.

    Args:
        features: The features.
        target: The targets.
        min_samples: The minimum number of samples.

    Raises:
        ValueError: if ``features`` and ``target`` are not matrices with
            the same number of samples, at least ``min_samples``.
    """
    if (
        features.ndim != 2
        or target.ndim != 2
        or len(features) != len(target)
        or len(features) < min_samples
    ):
        msg = (
            "Expected features of shape (num_samples, num_features) and a target of shape "
            f"(num_samples, num_outputs) with at least {min_samples} samples but received "
            f"{tuple(features.shape)} and {tuple(target.shape)}"
        )
        raise ValueError(msg)
