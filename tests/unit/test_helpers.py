from __future__ import annotations

import torch
from coola.equality import objects_are_equal

from tests.helpers import get_scalar_parameters, make_generator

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
