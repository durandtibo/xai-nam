from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from tests.integration.modules.utils import flatten_output
from tests.registry import CASES, ModuleCase

#################################
#     Tests for edge inputs     #
#################################


@pytest.mark.parametrize("case", CASES, ids=repr)
def test_empty_batch(case: ModuleCase) -> None:
    torch.manual_seed(0)
    module = case.build().eval()
    x = case.make_input()
    shapes = [(0, *output.shape[1:]) for output in flatten_output(module(x))]
    assert [output.shape for output in flatten_output(module(x[:0]))] == shapes


@pytest.mark.parametrize("case", CASES, ids=repr)
def test_non_contiguous_input(case: ModuleCase) -> None:
    torch.manual_seed(0)
    module = case.build().eval()
    x = case.make_input()
    # Same values as x, stored with the first and last dimensions swapped.
    strided = x.transpose(0, -1).contiguous().transpose(0, -1)
    assert objects_are_allclose(flatten_output(module(strided)), flatten_output(module(x)))


@pytest.mark.parametrize("case", CASES, ids=repr)
def test_double_precision(case: ModuleCase) -> None:
    torch.manual_seed(0)
    module = case.build().double().eval()
    outputs = flatten_output(module(case.make_input().double()))
    assert all(output.dtype == torch.float64 for output in outputs)
