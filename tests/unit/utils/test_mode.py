from __future__ import annotations

import pytest
from torch import nn

from xainam.utils.mode import module_mode


def _eval_and_fail(module: nn.Module) -> None:
    module.eval()
    msg = "interrupted"
    raise RuntimeError(msg)


#################################
#     Tests for module_mode     #
#################################


@pytest.mark.parametrize("mode", [True, False])
def test_module_mode_restores_the_mode(mode: bool) -> None:
    module = nn.Linear(4, 2).train(mode)
    with module_mode(module):
        module.train(not mode)
    assert module.training is mode


def test_module_mode_restores_each_submodule() -> None:
    module = nn.Sequential(nn.Linear(4, 2), nn.Linear(2, 1).eval())
    with module_mode(module):
        module.eval()
    assert [m.training for m in module.modules()] == [True, True, False]


def test_module_mode_restores_the_mode_after_an_error() -> None:
    module = nn.Linear(4, 2)
    with pytest.raises(RuntimeError, match=r"interrupted"), module_mode(module):
        _eval_and_fail(module)
    assert module.training
