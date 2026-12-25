from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.utils.tensor import get_available_devices

from tests.helpers import make_generator
from tests.integration.modules.utils import flatten_output
from tests.registry import CASES, MODEL_CASES, ModuleCase
from xainam.losses import BCEWithLogitsLoss, MSELoss
from xainam.testing import is_loss_decreasing_with_adam, is_loss_decreasing_with_sgd

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import nn

# The layers without parameters have nothing to train.
TRAINABLE_CASES = [case for case in CASES if list(case.build().parameters())]
FUNCTIONS = [is_loss_decreasing_with_adam, is_loss_decreasing_with_sgd]
# The loss is evaluated in eval mode, where the running statistics of batch normalization lag
# behind the weights during the first steps.
N_ITERATIONS = 100


def _prepare(case: ModuleCase, device: str = "cpu") -> tuple[nn.Module, torch.Tensor, torch.Size]:
    r"""Build the module and the input of a case, and get the shape of
    its output."""
    torch.manual_seed(0)
    module = case.build().to(device)
    feature = case.make_input().to(device)
    with torch.no_grad():
        shape = flatten_output(module.eval()(feature))[0].shape
    return module.train(), feature, shape


##############################
#     Tests for training     #
##############################


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("function", FUNCTIONS)
@pytest.mark.parametrize("case", TRAINABLE_CASES, ids=repr)
def test_loss_is_decreasing(case: ModuleCase, function: Callable[..., bool], device: str) -> None:
    module, feature, shape = _prepare(case, device)
    target = torch.randn(shape, generator=make_generator(1)).to(device)
    assert function(module, MSELoss(), feature, target, lr=0.01, n_iterations=N_ITERATIONS)


@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_classification_loss_is_decreasing(case: ModuleCase) -> None:
    module, feature, shape = _prepare(case)
    target = torch.rand(shape, generator=make_generator(1)).round()
    assert is_loss_decreasing_with_adam(
        module, BCEWithLogitsLoss(), feature, target, lr=0.01, n_iterations=N_ITERATIONS
    )
