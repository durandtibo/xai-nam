from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_allclose
from coola.utils.tensor import get_available_devices
from torch.utils.data import DataLoader, TensorDataset

from tests.conftest import lightning_available
from tests.helpers import make_generator
from xainam.data import make_additive_data
from xainam.losses import MSELoss
from xainam.metrics import rmse
from xainam.models import NAM
from xainam.penalties import BasePenalty, GroupLassoPenalty, OutputPenalty, WeightDecayPenalty
from xainam.training import fit, train_gaminet
from xainam.training.lightning import AdditiveLightningModule
from xainam.utils.imports import is_lightning_available

if is_lightning_available():
    import lightning

if TYPE_CHECKING:
    from collections.abc import Sequence

    from xainam.models import AdditiveModel


def _data() -> tuple[torch.Tensor, torch.Tensor]:
    data = make_additive_data(64, names=("linear", "quadratic"), generator=make_generator())
    return data.features, data.targets


#########################
#     Tests for fit     #
#########################


def test_fit_decreases_the_validation_loss() -> None:
    torch.manual_seed(0)
    x, y = _data()
    history = fit(
        NAM(2, hidden_sizes=(16,)),
        x,
        y,
        loss=MSELoss(),
        val_features=x,
        val_target=y,
        penalties=[OutputPenalty(0.001), WeightDecayPenalty(1e-6)],
        learning_rate=0.05,
        max_epochs=5,
        batch_size=16,
    )
    assert history[-1]["val_loss"] < history[0]["val_loss"]


def test_fit_applies_the_proximal_step() -> None:
    torch.manual_seed(0)
    model = NAM(2, hidden_sizes=(4,))
    penalty = GroupLassoPenalty(1000.0, method="proximal")
    fit(model, *_data(), loss=MSELoss(), penalties=[penalty], max_epochs=1, batch_size=16)
    assert all((p == 0).all() for p, _ in model.term_parameters())


def test_fit_in_train_gaminet() -> None:
    torch.manual_seed(0)
    x, y = _data()

    def fit_stage(model: AdditiveModel, penalties: Sequence[BasePenalty]) -> None:
        fit(model, x, y, loss=MSELoss(), penalties=penalties, max_epochs=2)

    model = train_gaminet(
        lambda pairs: NAM(2, pairs=pairs, hidden_sizes=(8,)),
        x,
        y,
        x,
        y,
        fit=fit_stage,
        loss=MSELoss(),
        max_pairs=1,
        heredity="none",
    )
    assert model.num_terms == 3


@pytest.mark.parametrize("device", get_available_devices())
def test_fit_model_on_device_with_data_on_cpu(device: str) -> None:
    torch.manual_seed(0)
    model = NAM(2, hidden_sizes=(4,)).to(device)
    x, y = _data()
    fit(
        model,
        x,
        y,
        loss=MSELoss(),
        val_features=x,
        val_target=y,
        metrics={"rmse": rmse},
        penalties=[OutputPenalty(0.001)],
        max_epochs=1,
    )
    assert model.intercept.device.type == torch.device(device).type


@lightning_available
@pytest.mark.filterwarnings("ignore:.*does not have many workers:UserWarning")
@pytest.mark.filterwarnings("ignore:GPU available but not used:UserWarning")
@pytest.mark.filterwarnings("ignore:.*isinstance.*LeafSpec.*:FutureWarning")
@pytest.mark.filterwarnings("ignore:You defined a `validation_step`:UserWarning")
def test_fit_matches_lightning() -> None:
    x, y = _data()
    torch.manual_seed(0)
    model = NAM(2, hidden_sizes=(16,))
    torch.manual_seed(0)
    reference = NAM(2, hidden_sizes=(16,))
    fit(
        model,
        x,
        y,
        loss=MSELoss(),
        penalties=[OutputPenalty(0.001)],
        max_epochs=3,
        batch_size=16,
        shuffle=False,
        learning_rate=0.02,
        lr_decay=0.9,
    )
    module = AdditiveLightningModule(
        reference,
        MSELoss(),
        penalties=[OutputPenalty(0.001)],
        learning_rate=0.02,
        lr_decay=0.9,
    )
    trainer = lightning.Trainer(
        max_epochs=3,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module, DataLoader(TensorDataset(x, y), batch_size=16))
    assert objects_are_allclose(model.eval()(x).prediction, reference.eval()(x).prediction)
