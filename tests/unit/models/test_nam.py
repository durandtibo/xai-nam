from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import SIZES, make_generator
from xainam.models import NAM, MultitaskNAM

#########################
#     Tests for NAM     #
#########################


def test_nam_terms() -> None:
    assert NAM(num_features=3).terms == ((0,), (1,), (2,))


def test_nam_shape_module_options() -> None:
    model = NAM(2, 3, hidden_sizes=(4,), activation="exu")
    assert (
        model.shape_module.num_terms,
        model.shape_module.out_features,
        model.shape_module.hidden_sizes,
        model.shape_module.activation,
    ) == (2, 3, (4,), "exu")


@pytest.mark.parametrize("num_outputs", [1, 3])
def test_nam_forward_shapes(num_outputs: int) -> None:
    output = NAM(4, num_outputs, hidden_sizes=(8,))(torch.zeros(5, 4))
    assert (output.prediction.shape, output.contributions.shape) == (
        (5, num_outputs),
        (5, 4, num_outputs),
    )


@pytest.mark.parametrize("activation", ["relu", "exu"])
def test_nam_equals_separate_feature_networks(activation: str) -> None:
    torch.manual_seed(0)
    model = NAM(3, hidden_sizes=(4,), activation=activation)
    params = dict(model.named_parameters())
    weight, bias = params["shape_module.layers.0.weight"], params["shape_module.layers.0.bias"]
    last = params["shape_module.layers.3.weight"]
    x = torch.rand(6, 3, generator=make_generator()) * 2 - 1

    def network(i: int) -> torch.Tensor:
        h = x[:, i : i + 1]
        if activation == "exu":
            h = ((h[..., None] - bias[i]) * weight[i].exp()).sum(dim=1).clamp(0, 1)
        else:
            h = torch.relu(h @ weight[i] + bias[i])
        return h @ last[i]

    expected = sum(network(i) for i in range(3))
    assert objects_are_allclose(model(x).prediction, expected, atol=1e-6)


def test_nam_contribution_of_a_feature_only_depends_on_it() -> None:
    torch.manual_seed(0)
    model = NAM(3, hidden_sizes=(4,))
    x = torch.rand(5, 3, generator=make_generator())
    changed = x.clone()
    changed[:, 2] += 1.0
    difference = (model(changed).contributions - model(x).contributions).abs().sum(dim=(0, 2))
    assert objects_are_equal(difference > 0, torch.tensor([False, False, True]))


def test_nam_feature_dropout_in_training_mode() -> None:
    torch.manual_seed(0)
    model = NAM(10, hidden_sizes=(4,), feature_dropout=0.5)
    contributions = model(torch.ones(20, 10)).contributions
    assert (contributions == 0).any()


def test_nam_eval_mode_is_deterministic() -> None:
    torch.manual_seed(0)
    model = NAM(3, hidden_sizes=(32,), dropout=0.5, feature_dropout=0.5).eval()
    x = torch.ones(4, 3)
    assert objects_are_equal(tuple(model(x)), tuple(model(x)))


@pytest.mark.parametrize("device", get_available_devices())
def test_nam_device(device: str) -> None:
    model = NAM(3, hidden_sizes=(4,)).to(device)
    assert model(torch.zeros(2, 3, device=device)).prediction.device == torch.device(device)


@pytest.mark.parametrize("name", ["num_features", "num_outputs"])
def test_nam_size_too_small(name: str) -> None:
    kwargs: dict[str, Any] = {"num_features": 2, "num_outputs": 1} | {name: 0}
    with pytest.raises(ValueError, match=name):
        NAM(**kwargs)


def test_nam_invalid_activation() -> None:
    with pytest.raises(ValueError, match=r"activation"):
        NAM(2, activation="gelu")


##################################
#     Tests for MultitaskNAM     #
##################################


def test_multitask_nam_default_num_subnets() -> None:
    assert MultitaskNAM(2, 3).num_subnets == 3


def test_multitask_nam_task_weight_shape() -> None:
    assert MultitaskNAM(2, 3, num_subnets=5).task_weight.shape == (2, 5, 3)


def test_multitask_nam_task_weight_init_bound() -> None:
    torch.manual_seed(0)
    # The bound is 1 / sqrt(4).
    assert MultitaskNAM(20, 20, num_subnets=4).task_weight.abs().max().item() <= 0.5


@pytest.mark.parametrize("num_subnets", [1, 2, 5])
def test_multitask_nam_forward_shapes(num_subnets: int) -> None:
    output = MultitaskNAM(4, 3, num_subnets=num_subnets, hidden_sizes=(4,))(torch.zeros(5, 4))
    assert (output.prediction.shape, output.contributions.shape) == ((5, 3), (5, 4, 3))


def test_multitask_nam_equals_weighted_sum_of_subnets() -> None:
    torch.manual_seed(0)
    model = MultitaskNAM(2, 3, num_subnets=2, hidden_sizes=(4,))
    params = dict(model.named_parameters())
    weight, bias = params["shape_module.layers.0.weight"], params["shape_module.layers.0.bias"]
    last = params["shape_module.layers.3.weight"]
    x = torch.rand(6, 2, generator=make_generator())

    def subnet(feature: int, k: int) -> torch.Tensor:
        g = feature * 2 + k
        return torch.relu(x[:, feature : feature + 1] @ weight[g] + bias[g]) @ last[g]

    def shape_function(feature: int, task: int) -> torch.Tensor:
        weights = model.task_weight[feature, :, task]
        return weights[0] * subnet(feature, 0) + weights[1] * subnet(feature, 1)

    expected = torch.stack(
        [torch.cat([shape_function(f, t) for t in range(3)], dim=1) for f in range(2)], dim=1
    )
    assert objects_are_allclose(model(x).contributions, expected, atol=1e-6)


def test_multitask_nam_feature_dropout_drops_all_the_tasks() -> None:
    torch.manual_seed(0)
    model = MultitaskNAM(10, 3, hidden_sizes=(4,), feature_dropout=0.5)
    dropped = model(torch.ones(20, 10)).contributions == 0
    assert objects_are_equal(dropped.all(dim=2), dropped.any(dim=2))


@pytest.mark.parametrize("name", ["num_features", "num_tasks", "num_subnets"])
def test_multitask_nam_size_too_small(name: str) -> None:
    kwargs: dict[str, Any] = {"num_features": 2, "num_tasks": 2, "num_subnets": 2} | {name: 0}
    with pytest.raises(ValueError, match=name):
        MultitaskNAM(**kwargs)


###########################################
#     Tests for the dimensions of NAM     #
###########################################


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("batch_size", SIZES)
@pytest.mark.parametrize("num_features", SIZES)
@pytest.mark.parametrize("num_outputs", SIZES)
@pytest.mark.parametrize("mode", [True, False])
def test_nam_dimensions(
    *, device: str, batch_size: int, num_features: int, num_outputs: int, mode: bool
) -> None:
    model = NAM(num_features, num_outputs, hidden_sizes=(4,)).to(device).train(mode)
    output = model(torch.ones(batch_size, num_features, device=device))
    assert (
        output.prediction.shape,
        output.contributions.shape,
        output.prediction.dtype,
        output.prediction.device,
    ) == (
        (batch_size, num_outputs),
        (batch_size, num_features, num_outputs),
        torch.float32,
        torch.device(device),
    )


####################################################
#     Tests for the dimensions of MultitaskNAM     #
####################################################


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("batch_size", SIZES)
@pytest.mark.parametrize("num_features", SIZES)
@pytest.mark.parametrize("num_tasks", SIZES)
@pytest.mark.parametrize("num_subnets", SIZES)
@pytest.mark.parametrize("mode", [True, False])
def test_multitask_nam_dimensions(
    *, device: str, batch_size: int, num_features: int, num_tasks: int, num_subnets: int, mode: bool
) -> None:
    model = (
        MultitaskNAM(num_features, num_tasks, num_subnets=num_subnets, hidden_sizes=(4,))
        .to(device)
        .train(mode)
    )
    output = model(torch.ones(batch_size, num_features, device=device))
    assert (
        output.prediction.shape,
        output.contributions.shape,
        output.prediction.dtype,
        output.prediction.device,
    ) == (
        (batch_size, num_tasks),
        (batch_size, num_features, num_tasks),
        torch.float32,
        torch.device(device),
    )
