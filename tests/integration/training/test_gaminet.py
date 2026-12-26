from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from tests.conftest import lightning_available
from tests.helpers import make_generator
from xainam.losses import MSELoss
from xainam.models import NAM, AdditiveModel
from xainam.training import train_gaminet
from xainam.training.lightning import AdditiveLightningModule
from xainam.utils.imports import is_lightning_available

if is_lightning_available():
    import lightning

if TYPE_CHECKING:
    from collections.abc import Sequence

    from xainam.penalties import BasePenalty

##################################################
#     Tests for train_gaminet with lightning     #
##################################################


pytestmark = [
    lightning_available,
    pytest.mark.filterwarnings("ignore:.*does not have many workers:UserWarning"),
    pytest.mark.filterwarnings("ignore:GPU available but not used"),
    pytest.mark.filterwarnings("ignore:.*isinstance.*LeafSpec.*:FutureWarning"),
    pytest.mark.filterwarnings("ignore:You defined a `validation_step`"),
]


def test_train_gaminet_finds_the_interaction_and_prunes_a_useless_feature() -> None:
    torch.manual_seed(1)
    generator = make_generator()
    features = torch.rand(3000, 3, generator=generator) * 2 - 1
    truth = features[:, :1] + 2 * features[:, :1] * features[:, 1:2]
    target = truth + 0.1 * torch.randn(3000, 1, generator=generator)
    x, x_val, y, y_val = features[:2000], features[2000:], target[:2000], target[2000:]
    loader = DataLoader(
        TensorDataset(x, y), batch_size=128, shuffle=True, generator=make_generator(1)
    )

    def fit(model: AdditiveModel, penalties: Sequence[BasePenalty]) -> None:
        module = AdditiveLightningModule(
            model, loss=MSELoss(), penalties=penalties, learning_rate=0.02, lr_decay=0.9
        )
        trainer = lightning.Trainer(
            max_epochs=15,
            accelerator="cpu",
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(module, loader)

    # A pair of the useless feature can still refine the main effect of the first feature, which is
    # frozen while the pairs are trained: it lowers the loss by a few percent, hence the tolerance.
    model = train_gaminet(
        lambda pairs: NAM(3, pairs=pairs, hidden_sizes=(16, 16)),
        x,
        y,
        x_val,
        y_val,
        fit=fit,
        loss=MSELoss(),
        max_pairs=2,
        tolerance=0.1,
    )
    active = [model.terms[i] for i in model.active_terms]
    error = (model.eval()(features).prediction - truth).abs().mean().item()
    assert active == [(0,), (0, 1)]
    assert error < 0.1
