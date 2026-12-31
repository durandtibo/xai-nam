from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from torch import nn
from torch.optim import SGD

from xainam.models import AdditiveOutput
from xainam.testing.loss import (
    _compute_loss,
    is_loss_decreasing,
    is_loss_decreasing_with_adam,
    is_loss_decreasing_with_sgd,
)

if TYPE_CHECKING:
    from collections.abc import Callable

FUNCTIONS = [is_loss_decreasing_with_adam, is_loss_decreasing_with_sgd]


class AdditiveLinear(nn.Module):
    r"""Return the output of a linear layer as an ``AdditiveOutput``."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 2)

    def forward(self, input: torch.Tensor) -> AdditiveOutput:  # noqa: A002
        prediction = self.linear(input)
        return AdditiveOutput(prediction, prediction.unsqueeze(1))


def _data() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    return torch.rand(8, 4, generator=generator), torch.rand(8, 2, generator=generator)


def _linear() -> nn.Linear:
    torch.manual_seed(0)
    return nn.Linear(4, 2)


def _scalar_linear() -> nn.Linear:
    module = nn.Linear(1, 1, bias=False)
    nn.init.ones_(module.weight)
    return module


def _call(function: Callable[..., bool], module: nn.Module, **kwargs: Any) -> bool:
    feature, target = _data()
    if function is is_loss_decreasing:
        kwargs["optimizer"] = SGD(module.parameters(), lr=0.01)
    return function(
        module=module, criterion=nn.MSELoss(), features=feature, target=target, **kwargs
    )


###################################
#     Tests for _compute_loss     #
###################################


@pytest.mark.parametrize("module", [nn.Identity(), nn.Sequential()])
def test_compute_loss_tensor_output(module: nn.Module) -> None:
    loss = _compute_loss(module, nn.MSELoss(), torch.ones(2, 3), torch.zeros(2, 3))
    assert objects_are_equal(loss, torch.tensor(1.0))


def test_compute_loss_additive_output_uses_the_prediction() -> None:
    module = AdditiveLinear()
    feature, target = _data()
    loss = _compute_loss(module, nn.MSELoss(), feature, target)
    assert objects_are_allclose(loss, nn.functional.mse_loss(module.linear(feature), target))


########################################
#     Tests for is_loss_decreasing     #
########################################


@pytest.mark.parametrize("function", [is_loss_decreasing, *FUNCTIONS])
def test_is_loss_decreasing_true(function: Callable[..., bool]) -> None:
    assert _call(function, _linear())


def test_is_loss_decreasing_false_without_update() -> None:
    module = _linear()
    feature, target = _data()
    assert not is_loss_decreasing(
        module, nn.MSELoss(), SGD(module.parameters(), lr=0.0), feature, target
    )


def test_is_loss_decreasing_additive_output() -> None:
    torch.manual_seed(0)
    assert _call(is_loss_decreasing, AdditiveLinear())


def test_is_loss_decreasing_functional_criterion() -> None:
    module = _linear()
    feature, target = _data()
    assert is_loss_decreasing(
        module, nn.functional.mse_loss, SGD(module.parameters(), lr=0.01), feature, target
    )


@pytest.mark.parametrize("mode", [True, False])
def test_is_loss_decreasing_restores_the_mode(mode: bool) -> None:
    module = _linear().train(mode)
    _call(is_loss_decreasing, module)
    assert module.training is mode


def _train_with_dropout(global_seed: int) -> torch.Tensor:
    torch.manual_seed(0)
    module = nn.Sequential(nn.Linear(4, 2), nn.Dropout(0.5))
    torch.manual_seed(global_seed)
    _call(is_loss_decreasing, module, n_iterations=3)
    return next(module.parameters()).detach()


def test_is_loss_decreasing_is_deterministic() -> None:
    assert objects_are_equal(_train_with_dropout(1), _train_with_dropout(2))


@pytest.mark.parametrize("function", [is_loss_decreasing, *FUNCTIONS])
def test_is_loss_decreasing_does_not_change_the_global_seed(
    function: Callable[..., bool],
) -> None:
    module = _linear()
    state = torch.get_rng_state()
    _call(function, module)
    assert objects_are_equal(torch.get_rng_state(), state)


@pytest.mark.parametrize(("max_norm", "expected"), [(1.0, True), (None, False)])
def test_is_loss_decreasing_max_norm(max_norm: float | None, expected: bool) -> None:
    module = _scalar_linear()
    result = is_loss_decreasing(
        module,
        nn.MSELoss(),
        SGD(module.parameters(), lr=0.1),
        torch.full((1, 1), 10.0),
        torch.zeros(1, 1),
        max_norm=max_norm,
    )
    assert result is expected


@pytest.mark.parametrize("function", FUNCTIONS)
def test_is_loss_decreasing_with_optimizer_forwards_max_norm(
    function: Callable[..., bool],
) -> None:
    # Without clipping, a step of size 3 overshoots the minimum and the loss increases.
    assert not function(
        _scalar_linear(),
        nn.MSELoss(),
        torch.full((1, 1), 10.0),
        torch.zeros(1, 1),
        lr=3.0,
        max_norm=None,
    )


#####################################################
#     Tests for the validation of the arguments     #
#####################################################


@pytest.mark.parametrize("function", [is_loss_decreasing, *FUNCTIONS])
@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"n_iterations": 0}, ValueError, r"n_iterations must be greater than or equal to 1"),
        ({"n_iterations": 1.5}, TypeError, r"n_iterations must be an int"),
        ({"random_seed": 1.5}, TypeError, r"random_seed must be an int"),
        ({"max_norm": 0.0}, ValueError, r"max_norm must be greater than 0"),
        ({"max_norm": float("inf")}, ValueError, r"max_norm must be finite"),
        ({"max_norm": "a"}, TypeError, r"max_norm must be a real number"),
    ],
)
def test_is_loss_decreasing_invalid_argument(
    function: Callable[..., bool],
    kwargs: dict[str, Any],
    error: type[Exception],
    match: str,
) -> None:
    module = _linear()
    weight = module.weight.detach().clone()
    with pytest.raises(error, match=match):
        _call(function, module, **kwargs)
    assert objects_are_equal(module.weight.detach(), weight)


@pytest.mark.parametrize("function", FUNCTIONS)
@pytest.mark.parametrize(
    ("lr", "error", "match"),
    [
        (0.0, ValueError, r"lr must be greater than 0"),
        (float("nan"), ValueError, r"lr must be finite"),
        ("a", TypeError, r"lr must be a real number"),
    ],
)
def test_is_loss_decreasing_with_optimizer_invalid_lr(
    function: Callable[..., bool], lr: Any, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        _call(function, _linear(), lr=lr)
