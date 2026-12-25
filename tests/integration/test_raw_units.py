r"""Test that explanations can be expressed in the units of the raw
features."""

from __future__ import annotations

import torch

from tests.helpers import make_generator
from xainam.data import MinMaxScaler
from xainam.explain import shape_curves, shape_surfaces
from xainam.models import NAM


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
