from __future__ import annotations

import torch

from tests.helpers import make_generator
from xainam.data import SHAPE_FUNCTIONS, AdditiveData, make_additive_data
from xainam.explain import shape_curves
from xainam.losses import MSELoss
from xainam.models import NAM

NUM_SAMPLES = 2000
SMOOTH = ("linear", "quadratic", "sine", "zero")


def _fit(model: NAM, data: AdditiveData, epochs: int) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)
    loss = MSELoss()
    generator = make_generator(1)
    model.train()
    for _ in range(epochs):
        for index in torch.randperm(NUM_SAMPLES, generator=generator).split(128):
            optimizer.zero_grad()
            loss(model(data.features[index]).prediction, data.targets[index]).backward()
            optimizer.step()
        scheduler.step()
    model.eval()
    model.center(data.features)


def _errors(model: NAM, data: AdditiveData) -> list[float]:
    r"""Return the mean absolute error between each learned curve and
    the true function, both centered on the training data."""
    errors = []
    for curve, name in zip(shape_curves(model, data.features), data.names, strict=True):
        function = SHAPE_FUNCTIONS[name]
        truth = function(curve.x) - function(data.features[:, curve.feature]).mean()
        errors.append((curve.y[:, 0] - truth).abs().mean().item())
    return errors


############################################
#     Tests for the recovery of shapes     #
############################################


def test_nam_recovers_smooth_shape_functions() -> None:
    torch.manual_seed(0)
    data = make_additive_data(NUM_SAMPLES, names=SMOOTH, generator=make_generator())
    model = NAM(len(SMOOTH), hidden_sizes=(32, 32))
    _fit(model, data, epochs=30)
    assert max(_errors(model, data)) < 0.1


def test_exu_nam_recovers_a_jagged_shape_function() -> None:
    torch.manual_seed(0)
    data = make_additive_data(NUM_SAMPLES, names=("jagged", "linear"), generator=make_generator())
    model = NAM(2, hidden_sizes=(64, 32), activation="exu")
    _fit(model, data, epochs=40)
    assert max(_errors(model, data)) < 0.25
