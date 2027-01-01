from __future__ import annotations

import pytest
import torch
from coola.utils.tensor import get_available_devices

from tests.helpers import as_table, make_generator
from xainam.data import Schema
from xainam.data.synthetic import make_additive_data
from xainam.metrics import rmse
from xainam.models import NAM
from xainam.penalties import GroupLassoPenalty, OutputPenalty, WeightDecayPenalty
from xainam.tasks import Regression
from xainam.training import fit


def _data() -> tuple[torch.Tensor, torch.Tensor]:
    data = make_additive_data(64, names=("linear", "quadratic"), generator=make_generator())
    return data.features, data.require_target()


#########################
#     Tests for fit     #
#########################


def test_fit_decreases_the_validation_loss() -> None:
    torch.manual_seed(0)
    x, y = _data()
    history = fit(
        NAM(Schema.numeric(2), Regression(), hidden_sizes=(16,)),
        as_table(NAM(Schema.numeric(2), Regression(), hidden_sizes=(16,)), x, y),
        val=as_table(NAM(Schema.numeric(2), Regression(), hidden_sizes=(16,)), x, y),
        penalties=[OutputPenalty(0.001), WeightDecayPenalty(1e-6)],
        learning_rate=0.05,
        max_epochs=5,
        batch_size=16,
    )
    assert history[-1]["val_loss"] < history[0]["val_loss"]


def test_fit_raises_when_the_training_diverges() -> None:
    torch.manual_seed(0)
    x, y = _data()
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(16,))
    with pytest.raises(RuntimeError, match=r"The training diverged"):
        fit(model, as_table(model, x, y), val=as_table(model, x, y), learning_rate=1e30)
    assert torch.isfinite(model(x).outputs).all()


def test_fit_applies_the_proximal_step() -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    penalty = GroupLassoPenalty(1000.0, method="proximal")
    fit(model, as_table(model, *_data()), penalties=[penalty], max_epochs=1, batch_size=16)
    assert all((p == 0).all() for p, _ in model.weights())


@pytest.mark.parametrize("device", get_available_devices())
def test_fit_model_on_device_with_data_on_cpu(device: str) -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)).to(device)
    x, y = _data()
    fit(
        model,
        as_table(model, x, y),
        val=as_table(model, x, y),
        metrics={"rmse": rmse},
        penalties=[OutputPenalty(0.001)],
        max_epochs=1,
    )
    assert model.intercept.device.type == torch.device(device).type
