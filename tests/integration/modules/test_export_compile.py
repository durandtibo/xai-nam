from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from tests.integration.modules.utils import flatten_output
from tests.registry import CASES, ModuleCase

########################################
#     Tests for export and compile     #
########################################


@pytest.mark.parametrize("case", CASES, ids=repr)
def test_export(case: ModuleCase) -> None:
    torch.manual_seed(0)
    module = case.build().eval()
    x = case.make_input()
    program = torch.export.export(module, (x,))
    assert objects_are_allclose(flatten_output(program.module()(x)), flatten_output(module(x)))


@pytest.mark.parametrize("case", CASES, ids=repr)
def test_export_dynamic_batch_size(case: ModuleCase) -> None:
    torch.manual_seed(0)
    module = case.build().eval()
    program = torch.export.export(
        module, (case.make_input(),), dynamic_shapes=({0: torch.export.Dim("batch")},)
    )
    x = torch.cat([case.make_input(), case.make_input()])
    assert objects_are_allclose(flatten_output(program.module()(x)), flatten_output(module(x)))


@pytest.mark.parametrize("case", CASES, ids=repr)
def test_compile(case: ModuleCase) -> None:
    torch.manual_seed(0)
    module = case.build().eval()
    x = case.make_input()
    compiled = torch.compile(module, backend="aot_eager")
    assert objects_are_allclose(flatten_output(compiled(x)), flatten_output(module(x)))
