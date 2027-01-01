from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from tests.helpers import get_shape_module, make_generator
from xainam.data import Schema
from xainam.models import TimeNAM
from xainam.shapes import MLPShapeModule
from xainam.tasks import Regression


def _make() -> TimeNAM:
    torch.manual_seed(0)
    return TimeNAM(Schema.numeric(3), Regression(), hidden_sizes=(4,))


#############################
#     Tests for TimeNAM     #
#############################


def test_time_nam_terms() -> None:
    assert _make().terms == ((0, 2), (1, 2))


def test_time_nam_num_features_includes_the_time() -> None:
    assert _make().num_features == 3


def test_time_nam_term_is_a_function_of_the_feature_and_the_time() -> None:
    model = _make()
    x = torch.rand(5, 3, generator=make_generator())
    pairs = torch.stack([x[:, [0, 1]], x[:, [2, 2]]], dim=-1)
    assert objects_are_allclose(
        model(x).contributions, get_shape_module(model, MLPShapeModule)(pairs)
    )


def test_time_nam_weights() -> None:
    assert all(terms.tolist() == [0, 1] for _, terms in _make().weights())


@pytest.mark.parametrize("num_features", [0, 1])
def test_time_nam_invalid_num_features(num_features: int) -> None:
    with pytest.raises(ValueError, match=r"num_features"):
        TimeNAM(Schema.numeric(num_features), Regression())
