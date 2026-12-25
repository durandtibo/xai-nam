from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from tests.integration.modules.utils import flatten_output
from tests.registry import CASES, ModuleCase

###########################
#     Tests for state     #
###########################


@pytest.mark.parametrize("case", CASES, ids=repr)
def test_state_dict_round_trip(case: ModuleCase) -> None:
    torch.manual_seed(0)
    source = case.build().eval()
    target = case.build().eval()
    target.load_state_dict(source.state_dict(), strict=True)
    x = case.make_input()
    assert objects_are_equal(flatten_output(target(x)), flatten_output(source(x)))
