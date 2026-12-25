r"""Contain the pruning of the terms of an additive model."""

from __future__ import annotations

__all__ = ["prune_terms"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite, validate_ge, validate_int, validate_lt

from xainam.utils.mode import module_mode

if TYPE_CHECKING:
    from collections.abc import Sequence

    from xainam.losses import BaseLoss
    from xainam.models import BaseAdditiveModel


@torch.no_grad()
def prune_terms(
    model: BaseAdditiveModel,
    features: torch.Tensor,
    val_features: torch.Tensor,
    val_target: torch.Tensor,
    *,
    loss: BaseLoss,
    candidates: Sequence[int] | None = None,
    tolerance: float = 0.01,
) -> tuple[int, ...]:
    r"""Switch off the terms that do not improve the validation loss.

    This is the pruning of GAMI-Net. The candidate terms are ranked by
    the variance of their contribution on ``features``, then added one
    at a time, from the most important, to the model without any
    candidate. The model keeps the smallest number of candidates whose
    validation loss is at most ``tolerance`` (relative) above the lowest
    one. The other terms of the model are not changed.

    Args:
        model: A centered model. Its active terms are changed.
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

    Returns:
        The indices of the active terms after pruning.

    Raises:
        TypeError: if a candidate is not an integer.
        RuntimeError: if the model is not centered.
        ValueError: if a candidate is out of range, if ``tolerance`` is
            negative or not finite, if ``features`` has less than two
            samples, if the shape of an input is wrong, or if the
            validation loss is not finite (for example without
            validation samples, or with a model that diverged).

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.losses import MSELoss
        >>> from xainam.models import NAM
        >>> from xainam.training import prune_terms
        >>> x = torch.rand(20, 3, generator=torch.Generator().manual_seed(0))
        >>> model = NAM(num_features=3, hidden_sizes=(4,))
        >>> model.center(x)
        >>> target = model.bias.detach().expand(20, 1)  # no term helps to predict it
        >>> prune_terms(model, x, x, target, loss=MSELoss())
        ()

        ```
    """
    validate_finite(tolerance, name="tolerance")
    validate_ge(tolerance, 0.0, name="tolerance")
    if not model.is_centered:
        msg = "The model is not centered: call model.center(train_data) before pruning it"
        raise RuntimeError(msg)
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
    kept = [i for i in active if i not in ranked]

    with module_mode(model):
        model.eval()
        importance = model(features).contributions.var(dim=0).sum(dim=-1).tolist()
        contributions = model(val_features).contributions
    ranked.sort(key=lambda i: -importance[i])

    prediction = model.intercept + contributions[:, kept].sum(dim=1)
    losses = [loss(prediction, val_target).item()]
    for index in ranked:
        prediction = prediction + contributions[:, index]
        losses.append(loss(prediction, val_target).item())
    best = min(losses)
    validate_finite(best, name="the validation loss")
    size = next(i for i, value in enumerate(losses) if value <= best + tolerance * abs(best))
    model.set_active_terms(sorted(kept + ranked[:size]))
    return model.active_terms
