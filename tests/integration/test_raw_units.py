r"""Test that explanations are expressed in the units of the raw
features."""

from __future__ import annotations

import torch

from tests.helpers import as_table, categorical_schema, make_generator
from xainam.data import Schema
from xainam.explain import shape_curves, shape_surfaces
from xainam.models import NAM, NATT
from xainam.tasks import Regression


def test_curves_and_surfaces_use_the_units_of_the_raw_features() -> None:
    torch.manual_seed(0)
    raw = torch.rand(64, 2, generator=make_generator()) * torch.tensor([200.0, 4.0]) + 900.0
    model = NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,))
    model.initialize(as_table(model, raw))
    curve = shape_curves(model, as_table(model, raw), num_points=5)[0]
    surface = shape_surfaces(model, as_table(model, raw), num_points=5)[0]
    torch.testing.assert_close(curve.x[[0, -1]], torch.stack(raw[:, 0].aminmax()))
    torch.testing.assert_close(surface.y[[0, -1]], torch.stack(raw[:, 1].aminmax()))


def test_curves_keep_the_categorical_codes() -> None:
    torch.manual_seed(0)
    raw = torch.stack([torch.linspace(0.0, 100.0, 16), torch.arange(4.0).repeat(4)], dim=1)
    model = NATT(
        categorical_schema(2, {1: 4}),
        Regression(),
    )
    model.initialize(as_table(model, raw))
    curves = shape_curves(model, as_table(model, raw), num_points=4)
    torch.testing.assert_close(curves[1].x, torch.tensor([0.0, 1.0, 2.0, 3.0]))
    torch.testing.assert_close(curves[0].x[[0, -1]], torch.tensor([0.0, 100.0]))
