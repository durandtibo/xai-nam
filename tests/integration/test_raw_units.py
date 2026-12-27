r"""Test that explanations can be expressed in the units of the raw
features."""

from __future__ import annotations

import torch
from coola.equality import objects_are_equal

from tests.helpers import make_generator
from xainam.data import MinMaxScaler
from xainam.explain import shape_curves, shape_surfaces
from xainam.models import NAM, NATT


# Regression test: the curves of a model trained on scaled features were only available in the
# scaled space.
def test_curves_and_surfaces_use_the_units_of_the_raw_features() -> None:
    torch.manual_seed(0)
    raw = torch.rand(64, 2, generator=make_generator()) * torch.tensor([95.0, 4.0]) + 0.5
    scaler = MinMaxScaler(2).fit(raw)
    data = scaler(raw)
    model = NAM(2, pairs="all", hidden_sizes=(4,))
    curve = shape_curves(model, data, num_points=5, scaler=scaler)[0]
    surface = shape_surfaces(model, data, num_points=5, scaler=scaler)[0]
    torch.testing.assert_close(curve.x[[0, -1]], torch.stack(raw[:, 0].aminmax()))
    torch.testing.assert_close(surface.y[[0, -1]], torch.stack(raw[:, 1].aminmax()))


# Regression test: MinMaxScaler scaled the categorical codes, which NATT then read as other
# categories.
def test_partial_scaling_keeps_the_categorical_codes() -> None:
    torch.manual_seed(0)
    codes = torch.arange(4.0).repeat(4)
    raw = torch.stack([torch.linspace(0.0, 100.0, 16), codes], dim=1)
    scaler = MinMaxScaler(2, features=[0]).fit(raw)
    data = scaler(raw)
    model = NATT(2, categorical_features={1: 4})
    curves = shape_curves(model, data, num_points=5, scaler=scaler)
    assert objects_are_equal(data[:, 1], codes)
    torch.testing.assert_close(curves[1].x[[0, -1]], torch.tensor([0.0, 3.0]))
    torch.testing.assert_close(curves[0].x[[0, -1]], torch.tensor([0.0, 100.0]))
