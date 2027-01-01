from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_equal

from tests.helpers import get_shape_module, make_generator
from xainam.data import Schema
from xainam.models import DNAMite
from xainam.shapes import BinnedShapeModule
from xainam.tasks import Regression


def _make(num_outputs: int = 1) -> DNAMite:
    torch.manual_seed(0)
    return DNAMite(
        Schema.numeric(2), Regression(num_outputs), num_bins=4, embedding_dim=3, hidden_sizes=(5,)
    )


#############################
#     Tests for DNAMite     #
#############################


def test_dnamite_contributions_equal_the_shape_module() -> None:
    model = _make(num_outputs=2)
    x = torch.rand(4, 2, generator=make_generator())
    assert objects_are_equal(
        model(x).contributions, get_shape_module(model, BinnedShapeModule)(x.unsqueeze(-1))
    )


def test_dnamite_initialize() -> None:
    model = _make()
    model.initialize(torch.tensor([[0.0, 1.0], [1.0, 3.0]]))
    assert objects_are_equal(
        get_shape_module(model, BinnedShapeModule).edges[:, 0], torch.tensor([0.0, 0.0])
    )


def test_dnamite_handles_missing_values() -> None:
    model = _make()
    x = torch.tensor([[float("nan"), 0.0]])
    assert torch.isfinite(model(x, missing=x.isnan()).outputs).all()


def test_dnamite_weights() -> None:
    assert all(terms.tolist() == [0, 1] for _, terms in _make().weights())


def test_dnamite_invalid_num_features() -> None:
    with pytest.raises(ValueError, match=r"num_features"):
        DNAMite(Schema.numeric(0), Regression())


def test_dnamite_has_no_missing_values_argument() -> None:
    kwargs: dict[str, Any] = {"missing_values": True}
    with pytest.raises(TypeError, match=r"missing_values"):
        DNAMite(Schema.numeric(2), Regression(), **kwargs)
