r"""Contain the staged training of GAMI-Net.

Reference: GAMI-Net: An Explainable Neural Network based on Generalized
Additive Models with Structured Interactions. Yang Z., Zhang A.,
Sudjianto A. Pattern Recognition, 2021. (
https://arxiv.org/pdf/2003.07132)
"""

from __future__ import annotations

__all__ = ["train_gaminet"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_ge, validate_int

from xainam.interactions import interaction_strength, select_pairs
from xainam.models import NA2M
from xainam.penalties import MarginalClarityPenalty
from xainam.training.pruning import prune_terms
from xainam.utils.mode import module_mode
from xainam.utils.pairs import resolve_pairs

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from xainam.losses import BaseLoss
    from xainam.penalties import BasePenalty


def train_gaminet(
    features: torch.Tensor,
    target: torch.Tensor,
    val_features: torch.Tensor,
    val_target: torch.Tensor,
    *,
    fit: Callable[[NA2M, Sequence[BasePenalty]], None],
    loss: BaseLoss,
    max_pairs: int = 20,
    heredity: str = "weak",
    clarity_weight: float = 0.1,
    tolerance: float = 0.01,
    hidden_sizes: Sequence[int] = (40, 40, 40, 40, 40),
) -> NA2M:
    r"""Train a ``NA2M`` with the three stages of GAMI-Net.

    1. The main effects are trained, and the trivial ones are pruned
       with ``prune_terms``.
    2. The strongest pairs of the residuals that satisfy the heredity
       constraint are selected with FAST. They are trained with the
       marginal clarity penalty while the main effects are frozen, and
       the trivial ones are pruned.
    3. All the active terms are fine-tuned with the marginal clarity
       penalty.

    The model is centered on ``features`` after each stage. The training
    loop is given by ``fit``, so any loop can be used; it must train the
    parameters that require a gradient. A pruned term stays in
    ``model.terms`` but is inactive. If no pair is selected, the second
    stage is skipped and the penalties of the third stage are zero.

    The model has one output per column of ``target``, so ``loss`` must
    have ``compares_outputs_to_targets`` set to ``True``, like
    ``MSELoss`` and ``BCEWithLogitsLoss``. The survival, distributional
    and evidential losses are not supported.

    Args:
        features: The training features, of shape
            ``(num_samples, num_features)``. The model is created on
            their device, with their dtype promoted to at least
            ``float32``.
        target: The training targets, of shape
            ``(num_samples, num_outputs)``.
        val_features: The validation features, used by the pruning.
        val_target: The validation targets.
        fit: A function that trains the model in place, given the model
            and the penalties to add to the loss. It is called once per
            stage.
        loss: The loss of the predictions, used by the pruning and to
            compute the residuals.
        max_pairs: The maximum number of pairs.
        heredity: ``'none'``, ``'weak'`` or ``'strong'``.
        clarity_weight: The weight of the marginal clarity penalty.
        tolerance: The relative tolerance on the validation loss of the
            pruning.
        hidden_sizes: The number of units of each hidden layer of the
            subnetworks.

    Returns:
        The trained model, centered on ``features``.

    Raises:
        TypeError: if ``max_pairs`` or a size is not an integer.
        ValueError: if ``loss`` is not supported, if ``max_pairs`` is
            negative, if a size is lower
            than 1, if ``heredity`` is unknown, if ``clarity_weight`` or ``tolerance`` is negative,
            if ``features`` and ``target`` are not matrices with the
            same number of samples, if the features or the residuals
            have NaN or infinite values, or if the validation loss is
            not finite.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.losses import MSELoss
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
        >>> model = train_gaminet(x, y, x, y, fit=fit, loss=MSELoss(), max_pairs=1)
        >>> model.num_terms
        4

        ```
    """
    if not loss.compares_outputs_to_targets:
        msg = f"train_gaminet does not support {type(loss).__qualname__}"
        raise ValueError(msg)
    validate_int(max_pairs, name="max_pairs")
    validate_ge(max_pairs, 0, name="max_pairs")
    if features.ndim != 2 or target.ndim != 2 or len(features) != len(target):
        msg = (
            "Expected features of shape (num_samples, num_features) and a target of shape "
            f"(num_samples, num_outputs) but received {tuple(features.shape)} and "
            f"{tuple(target.shape)}"
        )
        raise ValueError(msg)
    num_features, num_outputs = features.shape[1], target.shape[1]
    clarity = MarginalClarityPenalty(clarity_weight)

    def prune(model: NA2M, candidates: range) -> None:
        r"""Prune some terms of the model with ``prune_terms``.

        Args:
            model: The centered model, changed in place.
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
        )

    dtype = torch.promote_types(features.dtype, torch.float32)
    model = NA2M(num_features, num_outputs, pairs=(), hidden_sizes=hidden_sizes).to(
        features.device, dtype
    )
    fit(model, ())
    model.center(features)
    prune(model, range(num_features))

    main_effects = set(model.active_terms)
    candidates = resolve_pairs(num_features)
    with torch.no_grad(), module_mode(model):
        model.eval()
        residuals = loss.compute_residuals(model(features).prediction, target)
    pairs = select_pairs(
        candidates,
        interaction_strength(features, residuals, pairs=candidates),
        num_pairs=max_pairs,
        main_effects=main_effects,
        heredity=heredity,
    )
    if pairs:
        model = _add_pairs(model, pairs, hidden_sizes=hidden_sizes)
        model.main_module.requires_grad_(requires_grad=False)
        fit(model, (clarity,))
        model.main_module.requires_grad_(requires_grad=True)
        model.center(features)
        prune(model, range(num_features, model.num_terms))

    fit(model, (clarity,))
    model.center(features)
    return model


def _add_pairs(model: NA2M, pairs: Sequence[Sequence[int]], *, hidden_sizes: Sequence[int]) -> NA2M:
    r"""Create a model with pairs that has the main effects of a model
    without pair.

    Args:
        model: The model of the main effects.
        pairs: The pairs of the new model.
        hidden_sizes: The number of units of each hidden layer of the
            subnetworks.

    Returns:
        The new model, on the device of ``model``. Its predictions are
            those of ``model`` plus the new pairs.
    """
    extended = NA2M(
        model.num_features, model.num_outputs, pairs=pairs, hidden_sizes=hidden_sizes
    ).to(model.bias.device, model.bias.dtype)
    extended.main_module.load_state_dict(model.main_module.state_dict())
    with torch.no_grad():
        extended.bias.copy_(model.bias)
        extended.offsets[: model.num_terms] = model.offsets
        extended.centered.copy_(model.centered)
    extended.set_active_terms([*model.active_terms, *range(model.num_terms, extended.num_terms)])
    return extended
