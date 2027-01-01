r"""Contain the pruning of the terms of an additive model."""

from __future__ import annotations

__all__ = ["prune_terms"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite, validate_ge, validate_isinstance

from xainam.data import validate_table_data
from xainam.models import AdditiveModel
from xainam.utils.device import find_device, move_to_module
from xainam.utils.loss import weighted_mean_loss
from xainam.utils.validation import validate_index

if TYPE_CHECKING:
    from collections.abc import Sequence

    from xainam.data import TableData


@torch.no_grad()
def prune_terms(
    model: AdditiveModel,
    train: TableData,
    val: TableData,
    *,
    candidates: Sequence[int] | None = None,
    tolerance: float = 0.01,
    batch_size: int = 4096,
) -> tuple[int, ...]:
    r"""Switch off the terms that do not improve the validation loss.

    This is the pruning of GAMI-Net. The candidate terms are ranked by
    the variance of their contribution on ``train``, then added one
    at a time, from the most important, to the model without any
    candidate. The model keeps the smallest number of candidates whose
    validation loss is at most ``tolerance`` (relative) above the lowest
    one. The others are switched off: each is replaced by its mean on
    ``train``. The other terms of the model are not changed.

    The validation loss of a row is multiplied by its weight. The
    ranking and the means do not use the weights.

    Args:
        model: The model. Its active terms are changed.
        train: The training data, used to rank the terms, with the
            schema of the model and at least two rows.
        val: The validation data, with the schema of the model and the
            targets that its task needs.
        candidates: The indices of the terms that may be switched off.
            ``None`` means all the active terms. Inactive candidates
            stay inactive, and duplicates are ignored.
        tolerance: The relative tolerance on the validation loss.
        batch_size: The number of rows evaluated at once.

    Returns:
        The indices of the active terms after pruning.

    Raises:
        TypeError: if the model is not an additive model, if ``train``
            or ``val`` is not a ``TableData``, if ``batch_size`` is not an
            integer, or if a candidate is not an integer.
        ValueError: if ``batch_size`` is lower than 1,
            or if a candidate is out of range, if ``tolerance`` is
            negative or not finite, if ``train`` or ``val`` does not have
            the schema of the model, if ``train`` has less than two rows,
            if ``val`` has no target, or if the validation loss is not
            finite (for example without validation samples, or with a
            model that diverged).

    Example:
        ```pycon
        >>> from xainam.data import Schema, TableData
        >>> import torch
        >>> from xainam.models import NAM
        >>> from xainam.tasks import Regression
        >>> from xainam.training import prune_terms
        >>> x = torch.rand(20, 3, generator=torch.Generator().manual_seed(0))
        >>> model = NAM(schema=Schema.numeric(3), task=Regression(), hidden_sizes=(4,))
        >>> with torch.no_grad():  # no term helps to predict the target
        ...     output = model(x)
        ...     target = (model.intercept + output.contributions.mean(dim=0).sum(dim=0)).expand(
        ...         20, 1
        ...     )
        ...
        >>> data = TableData(model.schema, x, target)
        >>> prune_terms(model, data, data)
        ()

        ```
    """
    validate_isinstance(model, AdditiveModel, name="model")
    validate_finite(tolerance, name="tolerance")
    validate_ge(tolerance, 0.0, name="tolerance")
    active = model.active_terms
    if candidates is None:
        candidates = active
    for index in candidates:
        validate_index(index, model.num_terms, name="candidates")
    validate_table_data(train, model.schema, name="train")
    validate_table_data(val, model.schema, name="val")
    target = val.require_target(name="val")
    if len(train) < 2:
        msg = f"Expected at least 2 rows in train but received {len(train)}"
        raise ValueError(msg)
    # A duplicated candidate is counted once.
    ranked = [i for i in dict.fromkeys(candidates) if i in active]

    model.task.validate_target(target)

    train_contributions = model.compute_contributions(train, batch_size=batch_size)
    contributions = model.compute_contributions(val, batch_size=batch_size)
    importance = train_contributions.var(dim=0).sum(dim=-1).tolist()
    # The loss and the predictions are computed on the device of the model.
    device = find_device(model, default=train.features.device)
    contributions = contributions.to(device)
    val_target = move_to_module(target, model)
    weight = None if val.weight is None else move_to_module(val.weight, model)
    means = train_contributions.mean(dim=0).to(device)
    ranked.sort(key=lambda i: -importance[i])

    others = [i for i in range(model.num_terms) if i not in ranked]
    # Without the candidates, each of them is replaced by its mean.
    prediction = model.intercept + contributions[:, others].sum(dim=1) + means[ranked].sum(dim=0)
    losses = [weighted_mean_loss(model.task.loss(prediction, val_target), weight).item()]
    for index in ranked:
        prediction = prediction + contributions[:, index] - means[index]
        losses.append(weighted_mean_loss(model.task.loss(prediction, val_target), weight).item())
    best = min(losses)
    validate_finite(best, name="the validation loss")
    size = next(i for i, value in enumerate(losses) if value <= best + tolerance * abs(best))
    model.switch_off(ranked[size:], train, batch_size=batch_size)
    return model.active_terms
