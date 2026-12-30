from __future__ import annotations

import pytest
import torch

from tests.integration.modules.utils import flatten_output
from tests.registry import CASES, ModuleCase

###############################
#     Tests for gradients     #
###############################


@pytest.mark.parametrize("case", CASES, ids=repr)
def test_gradcheck_float64(case: ModuleCase) -> None:
    torch.manual_seed(0)
    module = case.build().double().eval()
    x = case.make_input().double().requires_grad_()
    assert torch.autograd.gradcheck(lambda y: flatten_output(module(y))[0], (x,))


@pytest.mark.parametrize("case", [c for c in CASES if list(c.build().parameters())], ids=repr)
def test_every_parameter_gets_a_gradient(case: ModuleCase) -> None:
    torch.manual_seed(0)
    module = case.build()
    flatten_output(module(case.make_input()))[0].sum().backward()
    trainable = [(name, p) for name, p in module.named_parameters() if p.requires_grad]
    assert [name for name, p in trainable if p.grad is None] == []
