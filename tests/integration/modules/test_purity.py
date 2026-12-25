from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from tests.registry import CASES, ModuleCase

############################
#     Tests for purity     #
############################


@pytest.mark.parametrize("case", CASES, ids=repr)
def test_forward_does_not_mutate_its_input(case: ModuleCase) -> None:
    torch.manual_seed(0)
    x = case.make_input()
    case.build()(x)
    assert objects_are_equal(x, case.make_input())
