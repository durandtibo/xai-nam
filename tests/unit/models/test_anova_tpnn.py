from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from tests.helpers import as_table, make_generator
from xainam.data import Schema
from xainam.models import ANOVATPNN
from xainam.tasks import Regression


def _make(num_outputs: int = 1, **kwargs: Any) -> ANOVATPNN:
    torch.manual_seed(0)
    return ANOVATPNN(
        Schema.numeric(3), Regression(num_outputs), num_bases=3, num_reference=30, **kwargs
    )


def _x() -> torch.Tensor:
    return torch.rand(30, 3, generator=make_generator()) * 2 - 1


###############################
#     Tests for ANOVATPNN     #
###############################


@pytest.mark.parametrize(
    ("pairs", "expected"),
    [
        ("all", ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2))),
        ([], ((0,), (1,), (2,))),
        ([(2, 0)], ((0,), (1,), (2,), (2, 0))),
    ],
)
def test_anova_tpnn_terms(pairs: Any, expected: tuple) -> None:
    assert _make(pairs=pairs).terms == expected


def test_anova_tpnn_without_pairs() -> None:
    model = _make(pairs=[])
    x = _x()
    assert len(model.blocks) == 1
    module = model.get_submodule("blocks.0.shape_module")
    assert objects_are_equal(model(x).contributions, module(x.unsqueeze(-1)))


def test_anova_tpnn_contributions_of_the_pairs() -> None:
    model = _make(pairs=[(0, 2)])
    x = _x()
    expected = model.get_submodule("blocks.1.shape_module")(x[:, [0, 2]].unsqueeze(1))
    assert objects_are_allclose(model(x).contributions[:, 3:], expected)


def test_anova_tpnn_initialize_gives_zero_mean_terms() -> None:
    model = _make(pairs=[])
    x = _x()
    model.initialize(as_table(model, x))
    mean = model(x).contributions.mean(dim=0)
    assert objects_are_allclose(mean, torch.zeros(3, 1), atol=1e-5)


def test_anova_tpnn_initialize_of_the_pairs() -> None:
    model = _make(pairs=[(0, 2)])
    x = _x()
    model.initialize(as_table(model, x))
    reference = model.get_submodule("blocks.1.shape_module").get_buffer("reference")
    expected = model.scaler.scale(x)[:, [0, 2]].sort(dim=0).values
    assert objects_are_allclose(reference[:, 0], expected, atol=1e-6)


def test_anova_tpnn_initialize_invalid_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected data with the schema"):
        _make().initialize(as_table(Schema.numeric(2), torch.zeros(5, 2)))


@pytest.mark.parametrize(("pairs", "count"), [([], 1), ([(0, 1)], 2)])
def test_anova_tpnn_weights(pairs: list, count: int) -> None:
    assert len(_make(pairs=pairs).weights()) == count


def test_anova_tpnn_invalid_num_features() -> None:
    with pytest.raises(ValueError, match=r"num_features"):
        ANOVATPNN(Schema.numeric(0), Regression())
