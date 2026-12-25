from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_allclose
from torch.utils.data import DataLoader, TensorDataset

from tests.conftest import lightning_available
from tests.helpers import make_generator
from xainam.data import make_additive_data
from xainam.losses import BCEWithLogitsLoss, MSELoss
from xainam.metrics import auroc, rmse
from xainam.models import NAM
from xainam.penalties import GroupLassoPenalty, OutputPenalty, WeightDecayPenalty
from xainam.training.lightning import AdditiveLightningModule
from xainam.utils.imports import is_lightning_available

if is_lightning_available():
    import lightning

if TYPE_CHECKING:
    from pathlib import Path

# Warnings of lightning that are expected with a tiny CPU training. The others are errors.
pytestmark = [
    lightning_available,
    pytest.mark.filterwarnings("ignore:.*does not have many workers:UserWarning"),
    pytest.mark.filterwarnings("ignore:GPU available but not used:UserWarning"),
    pytest.mark.filterwarnings("ignore:.*isinstance.*LeafSpec.*:FutureWarning"),
    pytest.mark.filterwarnings("ignore:You defined a `validation_step`:UserWarning"),
]


def _loader(binary: bool = False) -> DataLoader:
    data = make_additive_data(64, names=("linear", "quadratic"), generator=make_generator())
    targets = (data.targets > 0.3).float() if binary else data.targets
    return DataLoader(TensorDataset(data.features, targets), batch_size=16)


def _trainer(path: Path, max_epochs: int = 5) -> lightning.Trainer:
    return lightning.Trainer(
        max_epochs=max_epochs,
        accelerator="cpu",
        default_root_dir=path,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )


########################################################
#     Tests for AdditiveLightningModule in Trainer     #
########################################################


def test_fit_decreases_the_validation_loss(tmp_path: Path) -> None:
    torch.manual_seed(0)
    module = AdditiveLightningModule(
        NAM(2, hidden_sizes=(16,)),
        MSELoss(),
        penalties=[OutputPenalty(0.001), WeightDecayPenalty(1e-6)],
        metrics={"rmse": rmse},
        learning_rate=0.05,
        lr_decay=0.99,
    )
    trainer = _trainer(tmp_path)
    before = trainer.validate(module, _loader(), verbose=False)[0]["val_loss"]
    trainer.fit(module, _loader(), _loader())
    assert trainer.callback_metrics["val_loss"].item() < before


def test_test_computes_the_metrics(tmp_path: Path) -> None:
    torch.manual_seed(0)
    module = AdditiveLightningModule(
        NAM(2, hidden_sizes=(16,)), BCEWithLogitsLoss(), metrics={"auroc": auroc}
    )
    results = _trainer(tmp_path).test(module, _loader(binary=True), verbose=False)
    assert sorted(results[0]) == ["test_auroc", "test_loss"]


def test_checkpoint_reload_gives_the_same_predictions(tmp_path: Path) -> None:
    torch.manual_seed(0)
    module = AdditiveLightningModule(NAM(2, hidden_sizes=(16,)), MSELoss())
    trainer = _trainer(tmp_path, max_epochs=1)
    trainer.fit(module, _loader())
    path = tmp_path / "model.ckpt"
    trainer.save_checkpoint(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        restored = AdditiveLightningModule.load_from_checkpoint(
            path, model=NAM(2, hidden_sizes=(16,)), loss=MSELoss(), weights_only=True
        )
    x = torch.rand(4, 2, generator=make_generator())
    assert objects_are_allclose(restored.eval()(x).prediction, module.eval()(x).prediction)


def test_fit_applies_the_proximal_step(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = NAM(2, hidden_sizes=(4,))
    penalty = GroupLassoPenalty(1000.0, method="proximal")
    module = AdditiveLightningModule(model, loss=MSELoss(), penalties=[penalty])
    _trainer(tmp_path, max_epochs=1).fit(module, _loader(), _loader())
    assert all((p == 0).all() for p, _ in model.term_parameters())
