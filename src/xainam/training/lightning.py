r"""Contain the ``LightningModule`` that trains an additive model."""

from __future__ import annotations

__all__ = ["AdditiveLightningModule"]

from typing import TYPE_CHECKING, Any

import torch
from coola.validation import validate_finite, validate_gt, validate_le
from torch import nn

from xainam.penalties import BasePenalty
from xainam.utils.imports import check_lightning, is_lightning_available

if TYPE_CHECKING or is_lightning_available():
    import lightning
else:  # pragma: no cover
    from xainam.utils.fallback.lightning import lightning

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from xainam.losses import BaseLoss
    from xainam.models import AdditiveOutput, BaseAdditiveModel


class AdditiveLightningModule(lightning.LightningModule):
    r"""Train an additive model with ``lightning``.

    The training objective is the loss of the predictions plus the
    penalties, optimized with Adam. After each optimizer step, the
    ``proximal_step`` of each penalty is applied with the current
    learning rate. The validation and test losses are
    computed without penalties, so ``val_loss`` can be used for early
    stopping. The metrics are computed on all the predictions of the
    validation (or test) epoch; with several processes, each process
    computes them on its own samples and the values are averaged.

    Logged values: ``train_loss``, ``train_objective``, ``val_loss``,
    ``test_loss``, ``val_<name>`` and ``test_<name>`` for each metric.

    Args:
        model: The additive model.
        loss: The loss of the predictions.
        penalties: The penalties added to the training objective.
        metrics: The metrics, by name. A metric is a function
            ``(prediction, target) -> scalar``. The predictions are the
            ones of the model (logits for a classification).
        learning_rate: The learning rate of Adam.
        lr_decay: The factor that multiplies the learning rate after
            each epoch. ``1.0`` keeps it constant.

    Raises:
        MissingPackageError: if ``lightning`` is not installed.
        ValueError: if ``learning_rate`` is not finite and strictly
            positive, or if ``lr_decay`` is not in ``(0, 1]``.

    Example:
        ```pycon
        >>> from xainam.losses import MSELoss
        >>> from xainam.models import NAM
        >>> from xainam.penalties import OutputPenalty
        >>> from xainam.training.lightning import AdditiveLightningModule
        >>> from xainam.utils.imports import is_lightning_available
        >>> if is_lightning_available():
        ...     module = AdditiveLightningModule(
        ...         NAM(num_features=3), loss=MSELoss(), penalties=[OutputPenalty(0.01)]
        ...     )
        ...

        ```
    """

    def __init__(
        self,
        model: BaseAdditiveModel,
        loss: BaseLoss,
        *,
        penalties: Iterable[BasePenalty] = (),
        metrics: Mapping[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] | None = None,
        learning_rate: float = 1e-3,
        lr_decay: float = 1.0,
    ) -> None:
        check_lightning()
        super().__init__()
        validate_finite(learning_rate, name="learning_rate")
        validate_gt(learning_rate, 0.0, name="learning_rate")
        validate_gt(lr_decay, 0.0, name="lr_decay")
        validate_le(lr_decay, 1.0, name="lr_decay")
        self.model = model
        self.loss = loss
        self.penalties: nn.ModuleList = nn.ModuleList(penalties)
        self.metrics = dict(metrics or {})
        self.learning_rate = float(learning_rate)
        self.lr_decay = float(lr_decay)
        self._predictions: list[torch.Tensor] = []
        self._targets: list[torch.Tensor] = []
        self.save_hyperparameters("learning_rate", "lr_decay")

    def forward(self, input: torch.Tensor) -> AdditiveOutput:  # noqa: A002
        r"""Apply the model.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``.

        Returns:
            The output of the model.
        """
        return self.model(input)

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:  # noqa: ARG002
        r"""Compute the training objective of a batch.

        Args:
            batch: The features and the targets.
            batch_idx: The index of the batch.

        Returns:
            The loss plus the penalties.
        """
        features, target = batch
        output = self.model(features)
        loss = self.loss(output.prediction, target)
        objective = loss
        for penalty in self.penalties:
            objective = objective + penalty(self.model, output.contributions)
        self._log_value("train_loss", loss, len(features))
        self._log_value("train_objective", objective, len(features))
        return objective

    def validation_step(self, batch: Any, batch_idx: int) -> None:  # noqa: ARG002
        r"""Compute the validation loss of a batch.

        Args:
            batch: The features and the targets.
            batch_idx: The index of the batch.
        """
        self._evaluation_step(batch, "val")

    def test_step(self, batch: Any, batch_idx: int) -> None:  # noqa: ARG002
        r"""Compute the test loss of a batch.

        Args:
            batch: The features and the targets.
            batch_idx: The index of the batch.
        """
        self._evaluation_step(batch, "test")

    def predict_step(self, batch: Any, batch_idx: int) -> AdditiveOutput:  # noqa: ARG002
        r"""Compute the output of a batch.

        Args:
            batch: The features, or the features and the targets.
            batch_idx: The index of the batch.

        Returns:
            The output of the model.
        """
        features = batch if isinstance(batch, torch.Tensor) else batch[0]
        return self.model(features)

    def on_validation_epoch_start(self) -> None:
        r"""Forget the outputs of the previous validation epoch."""
        self._clear_evaluation_outputs()

    def on_test_epoch_start(self) -> None:
        r"""Forget the outputs of the previous test epoch."""
        self._clear_evaluation_outputs()

    def on_validation_epoch_end(self) -> None:
        r"""Compute and log the metrics of the validation epoch."""
        self._log_metrics("val")

    def on_test_epoch_end(self) -> None:
        r"""Compute and log the metrics of the test epoch."""
        self._log_metrics("test")

    def optimizer_step(self, *args: Any, **kwargs: Any) -> None:
        r"""Update the parameters, then apply the proximal operators of
        the penalties.

        Args:
            *args: The arguments of
                ``lightning.LightningModule.optimizer_step``. The third
                one is the optimizer.
            **kwargs: The keyword arguments of the same method.
        """
        super().optimizer_step(*args, **kwargs)
        optimizer = args[2]
        for penalty in self.penalties:
            if isinstance(penalty, BasePenalty):
                penalty.proximal_step(self.model, optimizer.param_groups[0]["lr"])

    def configure_optimizers(self) -> Any:
        r"""Create the Adam optimizer and its learning rate schedule.

        Returns:
            The optimizer if ``lr_decay`` is ``1.0``, otherwise a
                dictionary with the optimizer and an ``ExponentialLR``
                scheduler stepped after each epoch.
        """
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        if self.lr_decay == 1.0:
            return optimizer
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=self.lr_decay)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    def _log_value(self, name: str, value: torch.Tensor, batch_size: int) -> None:
        r"""Log a value averaged over the samples of the epoch.

        Args:
            name: The name of the value.
            value: The value on a batch.
            batch_size: The number of samples of the batch.
        """
        self.log(name, value, on_step=False, on_epoch=True, batch_size=batch_size, prog_bar=True)

    def _evaluation_step(self, batch: Any, stage: str) -> None:
        r"""Compute the loss of a batch and keep the predictions for the
        metrics.

        Args:
            batch: The features and the targets.
            stage: ``'val'`` or ``'test'``.
        """
        features, target = batch
        prediction = self.model(features).prediction
        self._log_value(f"{stage}_loss", self.loss(prediction, target), len(features))
        if self.metrics:
            self._predictions.append(prediction.detach())
            self._targets.append(target.detach())

    def _clear_evaluation_outputs(self) -> None:
        r"""Forget the predictions and targets of the previous epoch."""
        self._predictions.clear()
        self._targets.clear()

    def _log_metrics(self, stage: str) -> None:
        r"""Compute and log the metrics on the predictions of the epoch.

        Args:
            stage: ``'val'`` or ``'test'``.
        """
        if not self._predictions:
            return
        prediction = torch.cat(self._predictions)
        target = torch.cat(self._targets)
        for name, metric in self.metrics.items():
            self.log(f"{stage}_{name}", metric(prediction, target), sync_dist=True)
        self._clear_evaluation_outputs()
