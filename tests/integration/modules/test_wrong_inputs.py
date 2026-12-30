from __future__ import annotations

import pytest
import torch

from tests.registry import CASES, ModuleCase
from xainam.models import AdditiveModel

##################################
#     Tests for wrong inputs     #
##################################


@pytest.mark.parametrize("case", [c for c in CASES if c.wrong_shape], ids=repr)
def test_wrong_shape_raises(case: ModuleCase) -> None:
    module = case.build()
    with pytest.raises(ValueError, match=r"shape"):
        module(torch.zeros(case.wrong_shape or ()))


@pytest.mark.parametrize(
    "case", [c for c in CASES if isinstance(c.build(), AdditiveModel)], ids=repr
)
def test_integer_features_raise(case: ModuleCase) -> None:
    model = case.build()
    assert isinstance(model, AdditiveModel)
    x = torch.zeros(4, model.num_features, dtype=torch.long)
    with pytest.raises(TypeError, match=r"Expected floating point features"):
        model(x)
