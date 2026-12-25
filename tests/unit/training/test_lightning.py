from __future__ import annotations

from typing import Any
from unittest.mock import Mock, call, patch

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.imports import MissingPackageError

from tests.conftest import lightning_available, lightning_not_available
from tests.helpers import make_generator
from xainam.losses import MSELoss
from xainam.metrics import rmse
from xainam.models import NAM
from xainam.penalties import OutputPenalty
from xainam.training.lightning import AdditiveLightningModule

MODULE = "xainam.training.lightning"

#############################################
#     Tests for AdditiveLightningModule     #
#############################################


def _module(**kwargs: Any) -> AdditiveLightningModule:
    torch.manual_seed(0)
    return AdditiveLightningModule(NAM(2, hidden_sizes=(4,)), MSELoss(), **kwargs)


def _batch() -> tuple[torch.Tensor, torch.Tensor]:
    generator = make_generator()
    return torch.rand(5, 2, generator=generator), torch.rand(5, 1, generator=generator)


@lightning_not_available
def test_additive_lightning_module_without_lightning() -> None:
    with pytest.raises(MissingPackageError, match=r"'lightning' package is required"):
        AdditiveLightningModule(NAM(2), MSELoss())


def test_additive_lightning_module_missing_lightning_check() -> None:
    with (
        patch(f"{MODULE}.check_lightning", side_effect=MissingPackageError("missing lightning")),
        pytest.raises(MissingPackageError, match=r"missing lightning"),
    ):
        AdditiveLightningModule(NAM(2), MSELoss())


@lightning_available
@pytest.mark.parametrize("learning_rate", [0.0, -1.0, float("inf")])
def test_additive_lightning_module_invalid_learning_rate(learning_rate: float) -> None:
    with pytest.raises(ValueError, match=r"learning_rate"):
        _module(learning_rate=learning_rate)


@lightning_available
@pytest.mark.parametrize("lr_decay", [0.0, 1.5])
def test_additive_lightning_module_invalid_lr_decay(lr_decay: float) -> None:
    with pytest.raises(ValueError, match=r"lr_decay"):
        _module(lr_decay=lr_decay)


@lightning_available
def test_additive_lightning_module_hyperparameters() -> None:
    assert dict(_module(learning_rate=0.1).hparams) == {"learning_rate": 0.1, "lr_decay": 1.0}


@lightning_available
def test_additive_lightning_module_forward() -> None:
    module = _module().eval()
    features, _ = _batch()
    assert objects_are_equal(tuple(module(features)), tuple(module.model(features)))


@lightning_available
def test_additive_lightning_module_training_step_without_penalty() -> None:
    module = _module().eval()
    features, target = _batch()
    with patch.object(module, "log"):
        objective = module.training_step((features, target), 0)
    assert objects_are_allclose(objective, MSELoss()(module(features).prediction, target))


@lightning_available
def test_additive_lightning_module_training_step_adds_penalties() -> None:
    module = _module(penalties=[OutputPenalty(2.0), OutputPenalty(1.0)]).eval()
    features, target = _batch()
    with patch.object(module, "log"):
        objective = module.training_step((features, target), 0)
    output = module(features)
    expected = MSELoss()(output.prediction, target) + 3.0 * output.contributions.square().mean()
    assert objects_are_allclose(objective, expected)


@lightning_available
def test_additive_lightning_module_training_step_logs() -> None:
    module = _module()
    with patch.object(module, "log") as log:
        module.training_step(_batch(), 0)
    assert [c.args[0] for c in log.call_args_list] == ["train_loss", "train_objective"]


@lightning_available
@pytest.mark.parametrize(("method", "name"), [("validation_step", "val"), ("test_step", "test")])
def test_additive_lightning_module_evaluation_step_logs_loss(method: str, name: str) -> None:
    module = _module()
    with patch.object(module, "log") as log:
        getattr(module, method)(_batch(), 0)
    assert log.call_args.args[0] == f"{name}_loss"


@lightning_available
def test_additive_lightning_module_predict_step_with_targets() -> None:
    module = _module().eval()
    features, target = _batch()
    output = module.predict_step((features, target), 0)
    assert objects_are_equal(tuple(output), tuple(module(features)))


@lightning_available
def test_additive_lightning_module_predict_step_with_features_only() -> None:
    module = _module().eval()
    features, _ = _batch()
    assert objects_are_equal(tuple(module.predict_step(features, 0)), tuple(module(features)))


@lightning_available
@pytest.mark.parametrize(
    ("start", "step", "end"),
    [
        ("on_validation_epoch_start", "validation_step", "on_validation_epoch_end"),
        ("on_test_epoch_start", "test_step", "on_test_epoch_end"),
    ],
)
def test_additive_lightning_module_metrics_use_all_batches(start: str, step: str, end: str) -> None:
    metric = Mock(return_value=torch.tensor(1.0))
    module = _module(metrics={"rmse": metric}).eval()
    features, target = _batch()
    with patch.object(module, "log"):
        getattr(module, start)()
        getattr(module, step)((features[:2], target[:2]), 0)
        getattr(module, step)((features[2:], target[2:]), 1)
        getattr(module, end)()
    assert objects_are_allclose(metric.call_args.args, (module(features).prediction, target))


@lightning_available
def test_additive_lightning_module_metrics_are_logged() -> None:
    module = _module(metrics={"rmse": rmse}).eval()
    features, target = _batch()
    with patch.object(module, "log") as log:
        module.validation_step((features, target), 0)
        module.on_validation_epoch_end()
    assert log.call_args == call(
        "val_rmse", rmse(module(features).prediction, target), sync_dist=True
    )


@lightning_available
def test_additive_lightning_module_metrics_without_batch() -> None:
    module = _module(metrics={"rmse": rmse})
    with patch.object(module, "log") as log:
        module.on_validation_epoch_end()
    log.assert_not_called()


@lightning_available
def test_additive_lightning_module_configure_optimizers() -> None:
    optimizer = _module(learning_rate=0.1).configure_optimizers()
    assert type(optimizer) is torch.optim.Adam
    assert optimizer.defaults["lr"] == 0.1


@lightning_available
def test_additive_lightning_module_configure_optimizers_with_decay() -> None:
    config = _module(lr_decay=0.5).configure_optimizers()
    assert config["lr_scheduler"].gamma == 0.5


@lightning_available
def test_additive_lightning_module_log_value() -> None:
    module = _module()
    with patch.object(module, "log") as log:
        module._log_value("x", torch.tensor(1.0), 3)
    log.assert_called_once_with(
        "x", torch.tensor(1.0), on_step=False, on_epoch=True, batch_size=3, prog_bar=True
    )


@lightning_available
def test_additive_lightning_module_evaluation_step_without_metrics_keeps_nothing() -> None:
    module = _module()
    with patch.object(module, "log"):
        module._evaluation_step(_batch(), "val")
    assert module._predictions == []


@lightning_available
def test_additive_lightning_module_clear_evaluation_outputs() -> None:
    module = _module(metrics={"rmse": rmse})
    with patch.object(module, "log"):
        module._evaluation_step(_batch(), "val")
    module._clear_evaluation_outputs()
    assert module._predictions == []
    assert module._targets == []


@lightning_available
def test_additive_lightning_module_log_metrics_clears_outputs() -> None:
    module = _module(metrics={"rmse": rmse})
    with patch.object(module, "log"):
        module._evaluation_step(_batch(), "val")
        module._log_metrics("val")
    assert module._predictions == []


@lightning_available
def test_additive_lightning_module_optimizer_step_applies_proximal_steps() -> None:
    penalty = OutputPenalty(0.1)
    module = _module(penalties=[penalty])
    optimizer = torch.optim.Adam(module.parameters(), lr=0.5)
    with (
        patch("lightning.LightningModule.optimizer_step") as step,
        patch.object(penalty, "proximal_step") as proximal,
    ):
        module.optimizer_step(0, 1, optimizer, None)
    assert step.call_args == call(0, 1, optimizer, None)
    assert proximal.call_args == call(module.model, 0.5)


@lightning_available
def test_additive_lightning_module_optimizer_step_skips_other_modules() -> None:
    module = _module(penalties=[torch.nn.Identity()])
    optimizer = torch.optim.Adam(module.parameters())
    with patch("lightning.LightningModule.optimizer_step") as step:
        module.optimizer_step(0, 0, optimizer, None)
    assert step.call_count == 1
