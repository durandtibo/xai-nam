from __future__ import annotations

import pytest
import torch

from tests.integration.modules.utils import flatten_output
from tests.registry import CASES, FLOAT16_OVERFLOWS, ModuleCase

PARAMS = [
    (case, dtype, value)
    for case in CASES
    for dtype in (torch.float16, torch.bfloat16)
    for value in (0.0, 1e-10, 1.0, -1.0, 1e3, -1e3)
    if dtype != torch.float16 or (case.name, abs(value)) not in FLOAT16_OVERFLOWS
]

##############################
#     Tests for numerics     #
##############################


@pytest.mark.parametrize(("case", "dtype", "value"), PARAMS, ids=str)
def test_outputs_and_gradients_are_finite(
    case: ModuleCase, dtype: torch.dtype, value: float
) -> None:
    torch.manual_seed(0)
    module = case.build().to(dtype)
    x = torch.full(case.shape, value, dtype=dtype, requires_grad=True)
    outputs = flatten_output(module(x))
    inputs = [x] if case.differentiable_input else []
    gradients = torch.autograd.grad(outputs[0].sum(), [*inputs, *module.parameters()])
    assert all(torch.isfinite(t).all() for t in (*outputs, *gradients))


@pytest.mark.parametrize("name", sorted({name for name, _ in FLOAT16_OVERFLOWS}))
def test_exempted_case_does_overflow_in_float16(name: str) -> None:
    torch.manual_seed(0)
    case = next(c for c in CASES if c.name == name)
    module = case.build().to(torch.float16)
    output = flatten_output(module(torch.full(case.shape, 1e3, dtype=torch.float16)))[0]
    assert not torch.isfinite(output).all()
