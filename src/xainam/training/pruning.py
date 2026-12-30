r"""Contain the pruning of the terms of an additive model."""

from __future__ import annotations

__all__ = ["prune_terms"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite, validate_ge, validate_int, validate_lt

from xainam.utils.capabilities import HasTerms, require_capability
from xainam.utils.contributions import compute_contributions_in_batches
from xainam.utils.device import find_device

if TYPE_CHECKING:
    from collections.abc import Sequence

    from xainam.losses import BaseLoss
    from xainam.models import AdditiveModel


@torch.no_grad()
def prune_terms(
    model: AdditiveModel,
    features: torch.Tensor,
    val_features: torch.Tensor,
    val_target: torch.Tensor,
    *,
    loss: BaseLoss,
    candidates: Sequence[int] | None = None,
    tolerance: float = 0.01,
    batch_size: int = 4096,
    missing: torch.Tensor | None = None,
    val_missing: torch.Tensor | None = None,
) -> tuple[int, ...]:
    r"""Switch off the terms that do not improve the validation loss.

    This is the pruning of GAMI-Net. The candidate terms are ranked by
    the variance of their contribution on ``features``, then added one
    at a time, from the most important, to the model without any
    candidate. The model keeps the smallest number of candidates whose
    validation loss is at most ``tolerance`` (relative) above the lowest
    one. The others are switched off: each is replaced by its mean on
    ``features``. The other terms of the model are not changed.

    Args:
        model: The model. Its active terms are changed.
        features: The training features, used to rank the terms, of
            shape ``(num_samples, num_features)`` with at least two
            samples.
        val_features: The validation features.
        val_target: The validation targets, of shape
            ``(num_val_samples, num_outputs)``.
        loss: The loss of the predictions.
        candidates: The indices of the terms that may be switched off.
            ``None`` means all the active terms. Inactive candidates
            stay inactive, and duplicates are ignored.
        tolerance: The relative tolerance on the validation loss.
        batch_size: The number of rows evaluated at once.
        missing: The mask of the missing values of ``features``, of the
            same shape and type ``bool``. ``features`` must be NaN exactly
            where it is ``True``. ``None`` gives no mask.
        val_missing: The mask of the missing values of ``val_features``, of the
            same shape and type ``bool``. ``val_features`` must be NaN exactly
            where it is ``True``. ``None`` gives no mask.

    Returns:
        The indices of the active terms after pruning.

    Raises:
        TypeError: if the model is not an additive model,
            or if ``batch_size`` is not an integer,
            or if a candidate is not an integer.
        ValueError: if ``batch_size`` is lower than 1,
            or if a candidate is out of range, if ``tolerance`` is
            negative or not finite, if ``features`` has less than two
            samples, if the shape of an input is wrong, or if the
            validation loss is not finite (for example without
            validation samples, or with a model that diverged).
        ValueError: if a mask does not match its features (see
            ``validate_missing_mask``), or is given to a model that does
            not handle the missing values.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.losses import MSELoss
        >>> from xainam.models import NAM
        >>> from xainam.training import prune_terms
        >>> x = torch.rand(20, 3, generator=torch.Generator().manual_seed(0))
        >>> model = NAM(num_features=3, hidden_sizes=(4,))
        >>> with torch.no_grad():  # no term helps to predict the target
        ...     output = model(x)
        ...     target = (model.intercept + output.contributions.mean(dim=0).sum(dim=0)).expand(
        ...         20, 1
        ...     )
        ...
        >>> prune_terms(model, x, x, target, loss=MSELoss())
        ()

        ```
    """
    require_capability(model, HasTerms)
    validate_finite(tolerance, name="tolerance")
    validate_ge(tolerance, 0.0, name="tolerance")
    active = model.active_terms
    if candidates is None:
        candidates = active
    for index in candidates:
        validate_int(index, name="candidates")
        validate_ge(index, 0, name="candidates")
        validate_lt(index, model.num_terms, name="candidates")
    if features.ndim != 2 or features.shape[0] < 2:
        msg = (
            "Expected features of shape (num_samples >= 2, num_features) "
            f"but received {tuple(features.shape)}"
        )
        raise ValueError(msg)
    # A duplicated candidate is counted once.
    ranked = [i for i in dict.fromkeys(candidates) if i in active]

    train_contributions = compute_contributions_in_batches(
        model, features, batch_size=batch_size, missing=missing
    )
    contributions = compute_contributions_in_batches(
        model, val_features, batch_size=batch_size, missing=val_missing
    )
    importance = train_contributions.var(dim=0).sum(dim=-1).tolist()
    # The loss and the predictions are computed on the device of the model.
    device = find_device(model, default=features.device)
    contributions = contributions.to(device)
    val_target = val_target.to(device)
    means = train_contributions.mean(dim=0).to(device)
    ranked.sort(key=lambda i: -importance[i])

    others = [i for i in range(model.num_terms) if i not in ranked]
    # Without the candidates, each of them is replaced by its mean.
    prediction = model.intercept + contributions[:, others].sum(dim=1) + means[ranked].sum(dim=0)
    losses = [loss(prediction, val_target).item()]
    for index in ranked:
        prediction = prediction + contributions[:, index] - means[index]
        losses.append(loss(prediction, val_target).item())
    best = min(losses)
    validate_finite(best, name="the validation loss")
    size = next(i for i, value in enumerate(losses) if value <= best + tolerance * abs(best))
    model.switch_off(ranked[size:], features, batch_size=batch_size, missing=missing)
    return model.active_terms
