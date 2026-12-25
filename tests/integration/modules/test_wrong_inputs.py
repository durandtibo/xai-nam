from __future__ import annotations

import pytest
import torch

from tests.registry import CASES, ModuleCase

##################################
#     Tests for wrong inputs     #
##################################


@pytest.mark.parametrize("case", [c for c in CASES if c.wrong_shape], ids=repr)
def test_wrong_shape_raises(case: ModuleCase) -> None:
    module = case.build()
    with pytest.raises(ValueError, match=r"shape"):
        module(torch.zeros(case.wrong_shape or ()))
