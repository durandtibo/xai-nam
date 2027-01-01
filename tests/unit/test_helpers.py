from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from tests.helpers import get_scalar_parameters, get_shape_module, make_generator
from xainam.data import Schema
from xainam.models import NAM
from xainam.shapes import MLPShapeModule, SplineShapeModule
from xainam.tasks import Regression

####################################
#     Tests for make_generator     #
####################################


def test_make_generator_same_seed_same_values() -> None:
    assert objects_are_equal(
        torch.rand(3, generator=make_generator(1)), torch.rand(3, generator=make_generator(1))
    )


def test_make_generator_different_seeds() -> None:
    assert not objects_are_equal(
        torch.rand(3, generator=make_generator(1)), torch.rand(3, generator=make_generator(2))
    )


###########################################
#     Tests for get_scalar_parameters     #
###########################################


def test_get_scalar_parameters() -> None:
    class Dummy:
        def __init__(self, a: int, b: float | None = None, c: str = "", *, d: bool = False) -> None:
            pass

    assert get_scalar_parameters(Dummy) == {"a": "int", "b": "float", "d": "bool"}


def test_get_scalar_parameters_without_scalar() -> None:
    def function(a: str) -> None:
        pass

    assert get_scalar_parameters(function) == {}


######################################
#     Tests for get_shape_module     #
######################################


def test_get_shape_module() -> None:
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    assert get_shape_module(model, MLPShapeModule) is model.get_submodule("blocks.0.shape_module")


def test_get_shape_module_of_a_block() -> None:
    model = NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(4,))
    assert get_shape_module(model, MLPShapeModule, index=1).in_features == 2


def test_get_shape_module_of_another_type() -> None:
    with pytest.raises(AssertionError, match=r"the block has a MLPShapeModule"):
        get_shape_module(NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)), SplineShapeModule)
