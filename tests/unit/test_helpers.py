from __future__ import annotations

import torch
from coola.equality import objects_are_equal

from tests.helpers import make_generator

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
