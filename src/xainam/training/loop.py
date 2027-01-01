r"""Contain the training loop of the additive models."""

from __future__ import annotations

__all__ = ["fit"]

import copy
import itertools
import logging
import math
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite, validate_gt, validate_isinstance, validate_le

from xainam.data import validate_table_data
from xainam.models import AdditiveModel
from xainam.models.ensemble import Ensemble
from xainam.utils.device import move_to_device, move_to_module
from xainam.utils.loss import weighted_mean_loss
from xainam.utils.mode import module_mode
from xainam.utils.validation import validate_positive_int

logger: logging.Logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from xainam.data import TableData
    from xainam.penalties import BasePenalty


def fit(
    model: AdditiveModel,
    train: TableData,
    *,
    val: TableData | None = None,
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

    The features are in their raw units, and the data have the schema of
    the model. The loss of a row is multiplied by its weight, if the
    data have weights. A model that is not
    ``initialized`` is initialized on the training data first, which
    fits its scaling, sets its bins, knots or thresholds, with
    ``generator`` for the models that draw them, and starts its intercept
    at the value that its task computes from the targets, unless its
    ``bias`` does not require a gradient. A model that is
    initialized keeps them, but a task that is not ``initialized``, such
    as that of a model initialized without targets, is initialized on the
    training targets.

    The task of the model gives the loss, how the batches are chosen and
    the default metrics.

    An ``Ensemble`` is rejected: its members are trained separately,
    then averaged.

    The training objective is the mean over the rows of the loss of the
    task, multiplied by the weight of the row, plus the penalties. The
    metrics and the intercept of the initialization do not use the
    weights. After each optimizer step, the ``proximal_step`` of each
    penalty is applied with the current learning rate. The validation
    loss is computed without penalties, on all the validation samples at
    once, like the metrics. The batches of an epoch are chosen by
    ``task.split_batches``, which keeps together the rows that the loss
    compares, such as the groups of ``CoxTime``. A last batch of a
    single row is merged into the previous one, because batch
    normalization cannot train on one row.

    With validation data, the model ends with the weights of the epoch
    of lowest validation loss. Without it, it keeps the weights of the
    last epoch.

    A training that diverges raises a ``RuntimeError``: the objective of
    each batch is checked before the optimizer step, and the validation
    loss and the parameters after each epoch. The model then gets back
    the weights and buffers that it had before the call.

    The training runs on the device of the model: the penalties are
    moved to it, and each batch is moved to it, so the
    data can stay on another device. The modes (train or eval) of the
    model are restored at the end.

    A missing value is NaN, and only a nullable feature of the schema can
    have one. A nullable feature without missing value in the training
    data is accepted, with a warning: the learned effect of its missing
    values stays zero, which is that of an average term only if the term
    is centred.

    Args:
        model: The additive model, trained in place. Only the parameters
            that require a gradient are trained, and there must be at
            least one.
        train: The training data, with the schema of the model and
            targets.
        val: The validation data, with the schema of the model and
            targets.
        penalties: The penalties added to the training objective.
        metrics: The metrics of the validation data, by name. A metric
            is a function ``(prediction, target) -> scalar``. The
            predictions are those of ``task.predict``, such as
            probabilities for a classification. ``None`` computes the
            metrics of the task (see ``Task.metrics``) and an empty
            mapping none.
        learning_rate: The learning rate of Adam.
        lr_decay: The factor that multiplies the learning rate after
            each epoch. ``1.0`` keeps it constant.
        max_epochs: The maximum number of epochs.
        batch_size: The number of samples of a batch, which a task can
            adapt (see ``Task.split_batches``).
        patience: The training stops after this number of epochs without
            a lower validation loss. ``None`` runs ``max_epochs``.
        shuffle: Whether to shuffle the samples, or the groups of
            samples of the task, at each epoch.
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
            ``PurifiedModel``, if ``train`` or ``val`` is not a
            ``TableData``, or if ``max_epochs``, ``batch_size`` or
            ``patience`` is not an integer.
        ValueError: if ``train`` or ``val`` does not have the schema of
            the model, has no target or no row, if ``max_epochs``,
            ``batch_size`` or ``patience`` is lower than 1, if
            ``learning_rate`` is not finite and strictly positive, if
            ``lr_decay`` is not in ``(0, 1]``, if ``metrics`` or
            ``patience`` is given without validation data, or if the task
            rejects the targets.
        RuntimeError: if the training objective of a batch, the
            validation loss of an epoch or a parameter of the model is
            not finite.

    Example:
        ```pycon
        >>> from xainam.data import Schema, TableData
        >>> import torch
        >>> from xainam.models import NAM
        >>> from xainam.tasks import Regression
        >>> from xainam.training import fit
        >>> x = torch.rand(32, 3, generator=torch.Generator().manual_seed(0))
        >>> y = x.sum(dim=1, keepdim=True)
        >>> model = NAM(schema=Schema.numeric(3), task=Regression(), hidden_sizes=(8,))
        >>> data = TableData(model.schema, x, y)
        >>> history = fit(model, data, val=data, max_epochs=2)
        >>> len(history)
        2
        >>> sorted(history[0])
        ['train_loss', 'train_objective', 'val_loss', 'val_rmse']

        ```
    """
    validate_isinstance(model, AdditiveModel, name="model")
    _validate_not_ensemble(model)
    _validate_trainable(model)
    _validate_hyperparameters(
        learning_rate=learning_rate,
        lr_decay=lr_decay,
        max_epochs=max_epochs,
        batch_size=batch_size,
        patience=patience,
    )
    _validate_data(model, train, val, required=bool(metrics) or patience is not None)
    task = model.task
    train_target = train.require_target(name="train")
    task.validate_target(train_target)
    if val is not None:
        task.validate_target(val.require_target(name="val"))
        if metrics is None:
            metrics = task.metrics()

    device = next(model.parameters()).device
    penalties = [penalty.to(device) for penalty in penalties]
    modules = (model, *penalties)
    parameters = dict.fromkeys(itertools.chain.from_iterable(m.parameters() for m in modules))
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=lr_decay)

    history: list[dict[str, float]] = []
    best_loss, best_epoch, best_state = float("inf"), 0, None
    initial_state = copy.deepcopy(model.state_dict())
    _warn_missing_effects(model, train.features)
    _initialize_model(model, train, generator=generator)
    with module_mode(model):
        for epoch in range(max_epochs):
            model.train()
            values = _train_epoch(
                model,
                train,
                penalties=penalties,
                optimizer=optimizer,
                batches=_merge_last_batch(
                    task.split_batches(
                        train_target, batch_size, shuffle=shuffle, generator=generator
                    )
                ),
            )
            if val is not None:
                model.eval()
                values |= _evaluate(
                    model,
                    val,
                    metrics=metrics or {},
                    batch_size=batch_size,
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


def _warn_missing_effects(model: AdditiveModel, features: torch.Tensor) -> None:
    r"""Log a warning for the nullable features without missing value.

    Args:
        model: The model.
        features: The training features.
    """
    columns = list(model.schema.nullable)
    if not columns:
        return
    observed = (~torch.isnan(features[:, columns]).any(dim=0)).tolist()
    names = [model.schema.names[c] for c, ok in zip(columns, observed, strict=True) if ok]
    if names:
        logger.warning(
            "The nullable features %s have no missing value in the training data, so the "
            "effects of their missing values are not learned",
            names,
        )


def _initialize_model(
    model: AdditiveModel,
    data: TableData,
    *,
    generator: torch.Generator | None = None,
) -> None:
    r"""Initialize the model, or only its task, on the training data, if
    it is not.

    Args:
        model: The model.
        data: The training data, with targets.
        generator: The random number generator of ``initialize``.
    """
    if not model.initialized:
        model.initialize(data, generator=generator)
    elif not model.task.initialized:
        model.task.initialize(data.require_target())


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


def _validate_data(
    model: AdditiveModel,
    train: TableData,
    val: TableData | None,
    *,
    required: bool,
) -> None:
    r"""Validate the training and validation data.

    Args:
        model: The model.
        train: The training data.
        val: The validation data, or ``None``.
        required: Whether an option needs the validation data.

    Raises:
        TypeError: if ``train`` or ``val`` is not a ``TableData``.
        ValueError: if ``train`` or ``val`` does not have the schema of
            the model, has no target or no row, or if ``val`` is required
            and missing.
    """
    validate_table_data(train, model.schema, name="train")
    train.require_target(name="train")
    validate_gt(len(train), 0, name="number of rows of train")
    if val is not None:
        validate_table_data(val, model.schema, name="val")
        val.require_target(name="val")
        validate_gt(len(val), 0, name="number of rows of val")
    elif required:
        msg = "metrics and patience need val"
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
    data: TableData,
    *,
    penalties: Sequence[BasePenalty],
    optimizer: torch.optim.Optimizer,
    batches: Sequence[torch.Tensor],
) -> dict[str, float]:
    r"""Do one optimizer step per batch.

    The epoch stops at the first batch whose objective is not finite,
    before its optimizer step.

    Args:
        model: The model, in training mode.
        data: The training data.
        penalties: The penalties added to the objective.
        optimizer: The optimizer.
        batches: The indices of the samples of each batch.

    Returns:
        ``train_loss`` and ``train_objective``, averaged over the
            samples, or those of the batch that stopped the epoch.
    """
    target = data.require_target()
    total_loss, total_objective, count = 0.0, 0.0, 0
    for index in batches:
        optimizer.zero_grad()
        output = model(move_to_device(data.features[index], model))
        value = weighted_mean_loss(
            model.task.loss(output.outputs, move_to_module(target[index], model)),
            None if data.weight is None else move_to_module(data.weight[index], model),
        )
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
    data: TableData,
    *,
    metrics: Mapping[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]],
    batch_size: int,
) -> dict[str, float]:
    r"""Compute the loss and the metrics of the validation data.

    Args:
        model: The model, in evaluation mode.
        data: The validation data.
        metrics: The metrics, by name.
        batch_size: The number of rows evaluated at once.

    Returns:
        ``val_loss`` and ``val_<name>`` for each metric. A loss that is
            not finite is returned alone: the metrics can reject the
            predictions of a diverged model.
    """
    outputs = torch.cat(
        [model(move_to_device(batch, model)).outputs for batch in data.features.split(batch_size)]
    )
    target = move_to_module(data.require_target(), model)
    weight = None if data.weight is None else move_to_module(data.weight, model)
    values = {"val_loss": weighted_mean_loss(model.task.loss(outputs, target), weight).item()}
    if not math.isfinite(values["val_loss"]):
        return values
    prediction = model.task.predict(outputs)
    for name, metric in metrics.items():
        values[f"val_{name}"] = metric(prediction, target).item()
    return values
