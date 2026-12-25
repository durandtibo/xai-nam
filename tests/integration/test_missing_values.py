from __future__ import annotations

import torch
from coola.equality import objects_are_allclose

from tests.helpers import make_generator
from xainam.losses import MSELoss
from xainam.models import NAM

##########################################
#     Tests for the missing values       #
##########################################


def test_nam_learns_the_effect_of_informative_missingness() -> None:
    torch.manual_seed(0)
    x = torch.rand(256, 1, generator=make_generator()) * 2 - 1
    missing = torch.rand(256, 1, generator=make_generator(1)) < 0.3
    target = torch.where(missing, 2.0, x)
    features = torch.where(missing, torch.nan, x)
    model = NAM(num_features=1, hidden_sizes=(16,))
    model.enable_missing_values()
    loss = MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(300):
        optimizer.zero_grad()
        loss(model(features).prediction, target).backward()
        optimizer.step()
    with torch.no_grad():
        assert loss(model(features).prediction, target) < 0.01


def _make_model_and_input() -> tuple[NAM, torch.Tensor]:
    r"""Create a model that handles missing values, and an input with a
    missing value."""
    torch.manual_seed(0)
    model = NAM(num_features=3, hidden_sizes=(8,))
    model.enable_missing_values()
    x = torch.rand(5, 3, generator=make_generator())
    x[1, 0] = torch.nan
    return model.eval(), x


def test_export_with_missing_values() -> None:
    model, x = _make_model_and_input()
    exported = torch.export.export(model, (x,)).module()
    assert objects_are_allclose(exported(x).prediction, model(x).prediction)


def test_compile_with_missing_values() -> None:
    model, x = _make_model_and_input()
    compiled = torch.compile(model, backend="aot_eager")
    assert objects_are_allclose(compiled(x).prediction, model(x).prediction)
