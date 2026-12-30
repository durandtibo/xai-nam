r"""Contain the training loop of the additive models."""

from __future__ import annotations

__all__ = ["fit"]

import copy
import itertools
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite, validate_gt, validate_le

from xainam.utils.capabilities import HasTerms, require_capability
from xainam.utils.missing import validate_missing_mask
from xainam.utils.mode import module_mode
from xainam.utils.validation import validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from xainam.losses import BaseLoss
    from xainam.models import AdditiveModel, AdditiveOutput
    from xainam.penalties import BasePenalty


def fit(
    model: AdditiveModel,
    features: torch.Tensor,
    target: torch.Tensor,
    *,
    loss: BaseLoss,
    val_features: torch.Tensor | None = None,
    val_target: torch.Tensor | None = None,
    missing: torch.Tensor | None = None,
    val_missing: torch.Tensor | None = None,
    penalties: Iterable[BasePenalty] = (),
    metrics: Mapping[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] | None = None,
    learning_rate: float = 1e-3,
    lr_decay: float = 1.0,
    max_epochs: int = 100,
    batch_size: int = 128,
    patience: int | None = None,
    shuffle: bool = True,
    generator: torch.Generator | None = None,
    callback: Callable[[int, dict[str, float]], None] | None = None,
) -> list[dict[str, float]]:
    r"""Train an additive model with Adam.

    The training objective is the loss of the predictions plus the
    penalties. After each optimizer step, the ``proximal_step`` of each
    penalty is applied with the current learning rate. The validation
    loss is computed without penalties, on all the validation samples at
    once, like the metrics. The batches of an epoch are chosen by
    ``loss.split_batches``, which keeps together the rows that the loss
    compares, such as the groups of ``CoxTimeLoss``.

    With validation data, the model ends with the weights of the epoch
    of lowest validation loss. Without it, or if no validation loss is
    lower than infinity, it keeps the weights of the last epoch.

    The training runs on the device of the model: the loss and the
    penalties are moved to it, and each batch is moved to it, so the
    data can stay on another device. The modes (train or eval) of the
    model are restored at the end.

    Missing values are marked with ``missing`` and ``val_missing``,
    which are split into the same batches as the features and given to
    the model. The model must handle them (see
    ``AdditiveModel.handles_missing``).

    Args:
        model: The additive model, trained in place. Only the parameters
            that require a gradient are trained.
        features: The training features, of shape
            ``(num_samples, num_features)``.
        target: The training targets, with ``num_samples`` rows.
        loss: The loss of the predictions.
        val_features: The validation features.
        val_target: The validation targets.
        missing: The mask of the missing values of ``features``, of the
            same shape and type ``bool``. ``features`` must be NaN
            exactly where it is ``True``. ``None`` gives no mask.
        val_missing: The same mask for ``val_features``.
        penalties: The penalties added to the training objective.
        metrics: The metrics of the validation data, by name. A metric
            is a function ``(prediction, target) -> scalar``. The
            predictions are the ones of the model (logits for a
            classification).
        learning_rate: The learning rate of Adam.
        lr_decay: The factor that multiplies the learning rate after
            each epoch. ``1.0`` keeps it constant.
        max_epochs: The maximum number of epochs.
        batch_size: The number of samples of a batch, which a loss can
            adapt (see ``BaseLoss.split_batches``).
        patience: The training stops after this number of epochs without
            a lower validation loss. ``None`` runs ``max_epochs``.
        shuffle: Whether to shuffle the samples, or the groups of
            samples of the loss, at each epoch.
        generator: The CPU generator of the shuffling.
        callback: A function called after each epoch with the index of
            the epoch and its values.

    Returns:
        The values of each epoch: ``train_loss``, ``train_objective``
            and, with validation data, ``val_loss`` and ``val_<name>``
            for each metric.

    Raises:
        TypeError: if the model is not an additive model,
            or if ``max_epochs``, ``batch_size`` or ``patience`` is
            not an integer.
        ValueError: if ``max_epochs``, ``batch_size`` or ``patience`` is
            lower than 1, if ``learning_rate`` is not finite and
            strictly positive, if ``lr_decay`` is not in ``(0, 1]``, if
            the features and targets are empty or do not have the same
            number of samples, if only one of ``val_features`` and
            ``val_target`` is given, or if ``metrics`` or ``patience``
            is given without validation data, or if ``loss.num_outputs``
            is set and differs from ``model.num_outputs``, if
            ``val_missing`` is given without validation data, if a mask
            does not have the shape of its features or the type
            ``bool``, if the features are not NaN exactly where it is
            ``True``, or if a mask is given to a model that does not
            handle the missing values.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.losses import MSELoss
        >>> from xainam.models import NAM
        >>> from xainam.training import fit
        >>> x = torch.rand(32, 3, generator=torch.Generator().manual_seed(0))
        >>> y = x.sum(dim=1, keepdim=True)
        >>> model = NAM(num_features=3, hidden_sizes=(8,))
        >>> history = fit(model, x, y, loss=MSELoss(), val_features=x, val_target=y, max_epochs=2)
        >>> len(history)
        2
        >>> sorted(history[0])
        ['train_loss', 'train_objective', 'val_loss']

        ```
    """
    require_capability(model, HasTerms)
    _validate_num_outputs(model, loss)
    validate_finite(learning_rate, name="learning_rate")
    validate_gt(learning_rate, 0.0, name="learning_rate")
    validate_gt(lr_decay, 0.0, name="lr_decay")
    validate_le(lr_decay, 1.0, name="lr_decay")
    validate_positive_int(max_epochs, name="max_epochs")
    validate_positive_int(batch_size, name="batch_size")
    if patience is not None:
        validate_positive_int(patience, name="patience")
    _validate_samples(features, target)
    _validate_validation_data(
        val_features, val_target, required=bool(metrics) or patience is not None
    )
    _validate_masks(features, missing, val_features=val_features, val_missing=val_missing)

    device = next(model.parameters()).device
    penalties = [penalty.to(device) for penalty in penalties]
    loss = loss.to(device)
    modules = (model, loss, *penalties)
    parameters = dict.fromkeys(itertools.chain.from_iterable(m.parameters() for m in modules))
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=lr_decay)

    history: list[dict[str, float]] = []
    best_loss, best_epoch, best_state = float("inf"), 0, None
    with module_mode(model):
        for epoch in range(max_epochs):
            model.train()
            values = _train_epoch(
                model,
                features,
                target,
                loss=loss,
                penalties=penalties,
                optimizer=optimizer,
                batches=loss.split_batches(
                    target, batch_size, shuffle=shuffle, generator=generator
                ),
                missing=missing,
            )
            scheduler.step()
            if val_features is not None and val_target is not None:
                model.eval()
                values |= _evaluate(
                    model,
                    val_features,
                    val_target,
                    loss=loss,
                    metrics=metrics or {},
                    batch_size=batch_size,
                    missing=val_missing,
                )
            history.append(values)
            if callback is not None:
                callback(epoch, dict(values))
            if "val_loss" not in values:
                continue
            if values["val_loss"] < best_loss:
                best_loss, best_epoch = values["val_loss"], epoch
                best_state = copy.deepcopy(model.state_dict())
            if patience is not None and epoch - best_epoch >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def _validate_num_outputs(model: AdditiveModel, loss: BaseLoss) -> None:
    r"""Validate that the model has the number of outputs that the loss
    needs.

    Args:
        model: The model.
        loss: The loss. A loss whose ``num_outputs`` is ``None`` needs
            one output per column of the targets, which is not checked
            here.

    Raises:
        ValueError: if ``loss.num_outputs`` is set and differs from
            ``model.num_outputs``.
    """
    if loss.num_outputs is not None and loss.num_outputs != model.num_outputs:
        msg = (
            f"{type(loss).__qualname__} needs a model with {loss.num_outputs} outputs but "
            f"{type(model).__qualname__} has {model.num_outputs}"
        )
        raise ValueError(msg)


def _validate_samples(features: torch.Tensor, target: torch.Tensor) -> None:
    r"""Validate that the features and targets have the same, non-zero,
    number of samples.

    Args:
        features: The features.
        target: The targets.

    Raises:
        ValueError: if there is no sample, or if the numbers of samples
            differ.
    """
    if len(features) == 0 or len(features) != len(target):
        msg = (
            "Expected features and targets with the same non-zero number of samples "
            f"but received {tuple(features.shape)} and {tuple(target.shape)}"
        )
        raise ValueError(msg)


def _validate_validation_data(
    features: torch.Tensor | None, target: torch.Tensor | None, *, required: bool
) -> None:
    r"""Validate the optional validation data.

    Args:
        features: The validation features.
        target: The validation targets.
        required: Whether an option needs the validation data.

    Raises:
        ValueError: if only one of ``features`` and ``target`` is given,
            if they are empty or do not have the same number of samples,
            or if they are required and missing.
    """
    if (features is None) != (target is None):
        msg = "Expected both val_features and val_target, or none of them"
        raise ValueError(msg)
    if features is not None and target is not None:
        _validate_samples(features, target)
    elif required:
        msg = "metrics and patience need val_features and val_target"
        raise ValueError(msg)


def _validate_masks(
    features: torch.Tensor,
    missing: torch.Tensor | None,
    *,
    val_features: torch.Tensor | None,
    val_missing: torch.Tensor | None,
) -> None:
    r"""Validate the optional masks of the missing values.

    Args:
        features: The training features.
        missing: The mask of ``features``.
        val_features: The validation features.
        val_missing: The mask of ``val_features``.

    Raises:
        ValueError: if ``val_missing`` is given without
            ``val_features``, or if a mask does not match its features
            (see ``validate_missing_mask``).
    """
    if missing is not None:
        validate_missing_mask(features, missing)
    if val_missing is None:
        return
    if val_features is None:
        msg = "val_missing needs val_features and val_target"
        raise ValueError(msg)
    validate_missing_mask(val_features, val_missing)


def _predict(
    model: AdditiveModel, features: torch.Tensor, missing: torch.Tensor | None
) -> AdditiveOutput:
    r"""Call the model on the device of its parameters.

    Args:
        model: The model.
        features: The features.
        missing: The mask of the missing values, or ``None``. It is only
            given to the model if it is not ``None``.

    Returns:
        The output of the model.
    """
    device = next(model.parameters()).device
    if missing is None:
        return model(features.to(device))
    return model(features.to(device), missing=missing.to(device))


def _train_epoch(
    model: AdditiveModel,
    features: torch.Tensor,
    target: torch.Tensor,
    *,
    loss: BaseLoss,
    penalties: Sequence[BasePenalty],
    optimizer: torch.optim.Optimizer,
    batches: Sequence[torch.Tensor],
    missing: torch.Tensor | None = None,
) -> dict[str, float]:
    r"""Do one optimizer step per batch.

    Args:
        model: The model, in training mode.
        features: The training features.
        target: The training targets.
        loss: The loss of the predictions.
        penalties: The penalties added to the objective.
        optimizer: The optimizer.
        batches: The indices of the samples of each batch.
        missing: The mask of the missing values of ``features``.

    Returns:
        ``train_loss`` and ``train_objective``, averaged over the
            samples.
    """
    device = next(model.parameters()).device
    total_loss, total_objective, count = 0.0, 0.0, 0
    for index in batches:
        optimizer.zero_grad()
        mask = None if missing is None else missing[index]
        output = _predict(model, features[index], mask)
        value = loss(output.prediction, target[index].to(device))
        objective = value
        for penalty in penalties:
            objective = objective + penalty(model, output.contributions)
        objective.backward()
        optimizer.step()
        for penalty in penalties:
            penalty.proximal_step(model, optimizer.param_groups[0]["lr"])
        total_loss += value.item() * len(index)
        total_objective += objective.item() * len(index)
        count += len(index)
    return {"train_loss": total_loss / count, "train_objective": total_objective / count}


@torch.no_grad()
def _evaluate(
    model: AdditiveModel,
    features: torch.Tensor,
    target: torch.Tensor,
    *,
    loss: BaseLoss,
    metrics: Mapping[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]],
    batch_size: int,
    missing: torch.Tensor | None = None,
) -> dict[str, float]:
    r"""Compute the loss and the metrics of the validation data.

    Args:
        model: The model, in evaluation mode.
        features: The validation features.
        target: The validation targets.
        loss: The loss of the predictions.
        metrics: The metrics, by name.
        batch_size: The number of rows evaluated at once.
        missing: The mask of the missing values of ``features``.

    Returns:
        ``val_loss`` and ``val_<name>`` for each metric.
    """
    device = next(model.parameters()).device
    batches = features.split(batch_size)
    masks = [None] * len(batches) if missing is None else missing.split(batch_size)
    prediction = torch.cat(
        [
            _predict(model, batch, mask).prediction
            for batch, mask in zip(batches, masks, strict=True)
        ]
    )
    target = target.to(device)
    values = {"val_loss": loss(prediction, target).item()}
    for name, metric in metrics.items():
        values[f"val_{name}"] = metric(prediction, target).item()
    return values
