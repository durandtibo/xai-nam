r"""Contain the training loop of the additive models."""

from __future__ import annotations

__all__ = ["fit"]

import copy
import itertools
import math
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite, validate_gt, validate_isinstance, validate_le

from xainam.models import AdditiveModel
from xainam.models.ensemble import Ensemble
from xainam.utils.device import move_to_device, move_to_module
from xainam.utils.missing import call_with_mask, split_with_mask, validate_features
from xainam.utils.mode import module_mode
from xainam.utils.validation import validate_feature_shape, validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from xainam.losses import BaseLoss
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

    The features are in their raw units. A model that is not
    ``initialized`` is initialized on the training features first, which
    fits its scaling and sets its bins, knots or thresholds, with
    ``generator`` for the models that draw them. A model that is
    initialized keeps them.

    An ``Ensemble`` is rejected: its members are trained separately,
    then averaged.

    The training objective is the loss of the predictions plus the
    penalties. After each optimizer step, the ``proximal_step`` of each
    penalty is applied with the current learning rate. The validation
    loss is computed without penalties, on all the validation samples at
    once, like the metrics. The batches of an epoch are chosen by
    ``loss.split_batches``, which keeps together the rows that the loss
    compares, such as the groups of ``CoxTimeLoss``. A last batch of a
    single row is merged into the previous one, because batch
    normalization cannot train on one row.

    With validation data, the model ends with the weights of the epoch
    of lowest validation loss. Without it, it keeps the weights of the
    last epoch.

    A training that diverges raises a ``RuntimeError``: the objective of
    each batch is checked before the optimizer step, and the validation
    loss and the parameters after each epoch. The model then gets back
    the weights and buffers that it had before the call.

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
            that require a gradient are trained, and there must be at
            least one.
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
        generator: The CPU generator of the shuffling, also given to
            ``initialize``.
        callback: A function called after each epoch with the index of
            the epoch and its values.

    Returns:
        The values of each epoch: ``train_loss``, ``train_objective``
            and, with validation data, ``val_loss`` and ``val_<name>``
            for each metric.

    Raises:
        TypeError: if the model is not an additive model, is an
            ``Ensemble`` or has no trainable parameter, such as a
            ``PurifiedModel``, or if ``max_epochs``, ``batch_size`` or ``patience`` is
            not an integer.
        ValueError: if ``features`` or ``val_features`` does not have
            the shape ``(num_samples, num_features)`` of the model, if
            ``max_epochs``, ``batch_size`` or ``patience`` is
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
            handle the missing values, or if ``loss`` does not accept the
            shape of the targets with the outputs of the model.
        RuntimeError: if the training objective of a batch, the
            validation loss of an epoch or a parameter of the model is
            not finite.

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
    validate_isinstance(model, AdditiveModel, name="model")
    _validate_not_ensemble(model)
    _validate_trainable(model)
    _validate_num_outputs(model, loss)
    _validate_hyperparameters(
        learning_rate=learning_rate,
        lr_decay=lr_decay,
        max_epochs=max_epochs,
        batch_size=batch_size,
        patience=patience,
    )
    _validate_samples(features, target)
    _validate_validation_data(
        val_features, val_target, required=bool(metrics) or patience is not None
    )
    _validate_widths(model, features, val_features=val_features)
    _validate_masks(features, missing, val_features=val_features, val_missing=val_missing)
    loss.validate_target(target)
    _validate_target_shape(model, loss, target)
    if val_target is not None:
        loss.validate_target(val_target)
        _validate_target_shape(model, loss, val_target)

    device = next(model.parameters()).device
    penalties = [penalty.to(device) for penalty in penalties]
    loss = loss.to(device)
    modules = (model, loss, *penalties)
    parameters = dict.fromkeys(itertools.chain.from_iterable(m.parameters() for m in modules))
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=lr_decay)

    history: list[dict[str, float]] = []
    best_loss, best_epoch, best_state = float("inf"), 0, None
    initial_state = copy.deepcopy(model.state_dict())
    _initialize_model(
        model, features, missing=missing, val_missing=val_missing, generator=generator
    )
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
                batches=_merge_last_batch(
                    loss.split_batches(target, batch_size, shuffle=shuffle, generator=generator)
                ),
                missing=missing,
            )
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
            _check_divergence(model, values, epoch=epoch, initial_state=initial_state)
            scheduler.step()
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


def _initialize_model(
    model: AdditiveModel,
    features: torch.Tensor,
    *,
    missing: torch.Tensor | None,
    val_missing: torch.Tensor | None,
    generator: torch.Generator | None = None,
) -> None:
    r"""Initialize the model on the training data, if it is not.

    Args:
        model: The model.
        features: The training features.
        missing: The mask of ``features``.
        val_missing: The mask of the validation features.
        generator: The random number generator of ``initialize``.

    Raises:
        ValueError: if a mask is given to a model that does not handle
            the missing values, which is then not modified.
    """
    if missing is not None or val_missing is not None:
        model._validate_handles_missing()
    if not model.initialized:
        model.initialize(features, generator=generator, missing=missing)


def _check_divergence(
    model: AdditiveModel,
    values: Mapping[str, float],
    *,
    epoch: int,
    initial_state: Mapping[str, object],
) -> None:
    r"""Check that the training did not diverge during an epoch.

    Args:
        model: The model. It is given back ``initial_state`` if the
            training diverged.
        values: The values of the epoch. The metrics are not checked.
        epoch: The index of the epoch.
        initial_state: The ``state_dict`` of the model before the
            training.

    Raises:
        RuntimeError: if the training objective, the validation loss or
            a parameter of the model is not finite.
    """
    if not math.isfinite(values["train_objective"]):
        name = "the training objective"
    elif not math.isfinite(values.get("val_loss", 0.0)):
        name = "the validation loss"
    elif not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
        name = "a parameter of the model"
    else:
        return
    model.load_state_dict(initial_state)
    msg = f"The training diverged at epoch {epoch}: {name} is not finite"
    raise RuntimeError(msg)


def _validate_not_ensemble(model: AdditiveModel) -> None:
    r"""Validate that the model is not an ensemble, whose members are
    trained separately.

    Args:
        model: The model.

    Raises:
        TypeError: if ``model`` is an ``Ensemble``.
    """
    if isinstance(model, Ensemble):
        msg = (
            "fit does not train an Ensemble: train its members separately, "
            "then average them with Ensemble"
        )
        raise TypeError(msg)


def _validate_hyperparameters(
    *,
    learning_rate: float,
    lr_decay: float,
    max_epochs: int,
    batch_size: int,
    patience: int | None,
) -> None:
    r"""Validate the hyperparameters of ``fit``.

    Args:
        learning_rate: The learning rate.
        lr_decay: The factor of the learning rate after each epoch.
        max_epochs: The maximum number of epochs.
        batch_size: The number of samples of a batch.
        patience: The patience of the early stopping, or ``None``.

    Raises:
        TypeError: if ``max_epochs``, ``batch_size`` or ``patience`` is
            not an integer.
        ValueError: if ``max_epochs``, ``batch_size`` or ``patience`` is
            lower than 1, if ``learning_rate`` is not finite and
            strictly positive, or if ``lr_decay`` is not in ``(0, 1]``.
    """
    validate_finite(learning_rate, name="learning_rate")
    validate_gt(learning_rate, 0.0, name="learning_rate")
    validate_gt(lr_decay, 0.0, name="lr_decay")
    validate_le(lr_decay, 1.0, name="lr_decay")
    validate_positive_int(max_epochs, name="max_epochs")
    validate_positive_int(batch_size, name="batch_size")
    if patience is not None:
        validate_positive_int(patience, name="patience")


def _validate_widths(
    model: AdditiveModel, features: torch.Tensor, *, val_features: torch.Tensor | None
) -> None:
    r"""Validate that the features have the number of features of the
    model.

    Args:
        model: The model.
        features: The training features.
        val_features: The validation features, or ``None``.

    Raises:
        ValueError: if ``features`` or ``val_features`` does not have the
            shape ``(num_samples, num_features)``.
    """
    validate_feature_shape(features, model.num_features)
    if val_features is not None:
        validate_feature_shape(val_features, model.num_features)


def _validate_trainable(model: AdditiveModel) -> None:
    r"""Validate that the model has parameters to train.

    Args:
        model: The model.

    Raises:
        TypeError: if no parameter of ``model`` requires a gradient.
    """
    if not any(parameter.requires_grad for parameter in model.parameters()):
        msg = f"The {type(model).__qualname__} has no trainable parameter"
        raise TypeError(msg)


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


def _validate_target_shape(model: AdditiveModel, loss: BaseLoss, target: torch.Tensor) -> None:
    r"""Validate that the loss accepts the shape of the targets with the
    predictions of the model, before any training.

    Args:
        model: The model.
        loss: The loss.
        target: The targets, with one row per sample.

    Raises:
        ValueError: if ``loss.validate_shapes`` rejects the shapes.
    """
    # Only the shapes are read, so the values of this prediction do not matter.
    loss.validate_shapes(
        target.new_empty((len(target), model.num_outputs), dtype=torch.float), target
    )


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
    r"""Validate the features and the optional masks of their missing
    values.

    Args:
        features: The training features.
        missing: The mask of ``features``.
        val_features: The validation features.
        val_missing: The mask of ``val_features``.

    Raises:
        ValueError: if ``val_missing`` is given without
            ``val_features``, or if a mask does not match its features
            (see ``validate_features``), in particular if the
            features have NaN values that are not masked.
    """
    validate_features(features, missing)
    if val_features is not None:
        validate_features(val_features, val_missing)
    elif val_missing is not None:
        msg = "val_missing needs val_features and val_target"
        raise ValueError(msg)


def _merge_last_batch(batches: Sequence[torch.Tensor]) -> Sequence[torch.Tensor]:
    r"""Merge a last batch of a single row into the previous batch.

    Batch normalization cannot train on a single row. Batches that all
    have one row, such as with ``batch_size=1``, are not changed.

    Args:
        batches: The indices of the samples of each batch.

    Returns:
        The batches, with every row in exactly one of them.
    """
    if len(batches) < 2 or len(batches[-1]) != 1 or len(batches[-2]) == 1:
        return batches
    return (*batches[:-2], torch.cat(list(batches[-2:])))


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

    The epoch stops at the first batch whose objective is not finite,
    before its optimizer step.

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
            samples, or those of the batch that stopped the epoch.
    """
    total_loss, total_objective, count = 0.0, 0.0, 0
    for index in batches:
        optimizer.zero_grad()
        mask = None if missing is None else missing[index]
        output = call_with_mask(model, move_to_device(features[index], model), mask)
        value = loss(output.prediction, move_to_module(target[index], model))
        objective = value
        for penalty in penalties:
            objective = objective + penalty(model, output.contributions)
        objective_value = objective.item()
        if not math.isfinite(objective_value):
            return {"train_loss": value.item(), "train_objective": objective_value}
        objective.backward()
        optimizer.step()
        for penalty in penalties:
            penalty.proximal_step(model, optimizer.param_groups[0]["lr"])
        total_loss += value.item() * len(index)
        total_objective += objective_value * len(index)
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
        ``val_loss`` and ``val_<name>`` for each metric. A loss that is
            not finite is returned alone: the metrics can reject the
            predictions of a diverged model.
    """
    prediction = torch.cat(
        [
            call_with_mask(model, move_to_device(batch, model), mask).prediction
            for batch, mask in split_with_mask(features, missing, batch_size)
        ]
    )
    target = move_to_module(target, model)
    values = {"val_loss": loss(prediction, target).item()}
    if not math.isfinite(values["val_loss"]):
        return values
    for name, metric in metrics.items():
        values[f"val_{name}"] = metric(prediction, target).item()
    return values
