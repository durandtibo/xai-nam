from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices
from torch import nn

from tests.helpers import SIZES, get_shape_module, make_generator
from xainam.data import Schema
from xainam.models import NAM, MultitaskNAM
from xainam.shapes import MLPShapeModule, MultitaskShapeModule
from xainam.tasks import Regression

#########################
#     Tests for NAM     #
#########################


def test_nam_terms() -> None:
    assert NAM(schema=Schema.numeric(3), task=Regression()).terms == ((0,), (1,), (2,))


def test_nam_shape_module_options() -> None:
    model = NAM(Schema.numeric(2), Regression(3), hidden_sizes=(4,), activation="exu")
    assert get_shape_module(model, MLPShapeModule).num_terms == 2
    assert get_shape_module(model, MLPShapeModule).out_features == 3
    assert get_shape_module(model, MLPShapeModule).hidden_sizes == (4,)
    assert get_shape_module(model, MLPShapeModule).activation == "exu"


@pytest.mark.parametrize("num_outputs", [1, 3])
def test_nam_forward_shapes(num_outputs: int) -> None:
    output = NAM(Schema.numeric(4), Regression(num_outputs), hidden_sizes=(8,))(torch.zeros(5, 4))
    assert output.outputs.shape == (5, num_outputs)
    assert output.contributions.shape == (5, 4, num_outputs)


@pytest.mark.parametrize("activation", ["relu", "exu"])
def test_nam_equals_separate_feature_networks(activation: str) -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(3), Regression(), hidden_sizes=(4,), activation=activation)
    params = dict(model.named_parameters())
    weight, bias = (
        params["blocks.0.shape_module.layers.0.weight"],
        params["blocks.0.shape_module.layers.0.bias"],
    )
    last = params["blocks.0.shape_module.layers.3.weight"]
    x = torch.rand(6, 3, generator=make_generator()) * 2 - 1

    def network(i: int) -> torch.Tensor:
        h = x[:, i : i + 1]
        if activation == "exu":
            h = ((h[..., None] - bias[i]) * weight[i].exp()).sum(dim=1).clamp(0, 1)
        else:
            h = torch.relu(h @ weight[i] + bias[i])
        return h @ last[i]

    expected = sum(network(i) for i in range(3))
    assert objects_are_allclose(model(x).outputs, expected, atol=1e-6)


def test_nam_contribution_of_a_feature_only_depends_on_it() -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(3), Regression(), hidden_sizes=(4,))
    x = torch.rand(5, 3, generator=make_generator())
    changed = x.clone()
    changed[:, 2] += 1.0
    difference = (model(changed).contributions - model(x).contributions).abs().sum(dim=(0, 2))
    assert objects_are_equal(difference > 0, torch.tensor([False, False, True]))


def test_nam_feature_dropout_in_training_mode() -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(10), Regression(), hidden_sizes=(4,), term_dropout=0.5)
    contributions = model(torch.ones(20, 10)).contributions
    assert (contributions == 0).any()


def test_nam_eval_mode_is_deterministic() -> None:
    torch.manual_seed(0)
    model = NAM(
        Schema.numeric(3), Regression(), hidden_sizes=(32,), dropout=0.5, term_dropout=0.5
    ).eval()
    x = torch.ones(4, 3)
    assert objects_are_equal(tuple(model(x)), tuple(model(x)))


@pytest.mark.parametrize("device", get_available_devices())
def test_nam_device(device: str) -> None:
    model = NAM(Schema.numeric(3), Regression(), hidden_sizes=(4,)).to(device)
    assert model(torch.zeros(2, 3, device=device)).outputs.device == torch.device(device)


def test_nam_size_too_small() -> None:
    with pytest.raises(ValueError, match="num_features"):
        NAM(Schema.numeric(0), Regression())


def test_nam_invalid_activation() -> None:
    with pytest.raises(ValueError, match=r"activation"):
        NAM(Schema.numeric(2), Regression(), activation="gelu")


##################################
#     Tests for MultitaskNAM     #
##################################


def test_multitask_nam_default_num_subnets() -> None:
    assert MultitaskNAM(Schema.numeric(2), Regression(3)).num_subnets == 3


def test_multitask_nam_task_weight_shape() -> None:
    assert get_shape_module(
        MultitaskNAM(Schema.numeric(2), Regression(3), num_subnets=5), MultitaskShapeModule
    ).task_weight.shape == (2, 5, 3)


def test_multitask_nam_task_weight_init_bound() -> None:
    torch.manual_seed(0)
    # The bound is 1 / sqrt(4).
    assert (
        get_shape_module(
            MultitaskNAM(Schema.numeric(20), Regression(20), num_subnets=4), MultitaskShapeModule
        )
        .task_weight.abs()
        .max()
        .item()
        <= 0.5
    )


@pytest.mark.parametrize("num_subnets", [1, 2, 5])
def test_multitask_nam_forward_shapes(num_subnets: int) -> None:
    output = MultitaskNAM(
        Schema.numeric(4), Regression(3), num_subnets=num_subnets, hidden_sizes=(4,)
    )(torch.zeros(5, 4))
    assert output.outputs.shape == (5, 3)
    assert output.contributions.shape == (5, 4, 3)


def test_multitask_nam_equals_weighted_sum_of_subnets() -> None:
    torch.manual_seed(0)
    model = MultitaskNAM(Schema.numeric(2), Regression(3), num_subnets=2, hidden_sizes=(4,))
    params = dict(model.named_parameters())
    weight, bias = (
        params["blocks.0.shape_module.network.layers.0.weight"],
        params["blocks.0.shape_module.network.layers.0.bias"],
    )
    last = params["blocks.0.shape_module.network.layers.3.weight"]
    x = torch.rand(6, 2, generator=make_generator())

    def subnet(feature: int, k: int) -> torch.Tensor:
        g = feature * 2 + k
        return torch.relu(x[:, feature : feature + 1] @ weight[g] + bias[g]) @ last[g]

    def shape_function(feature: int, task: int) -> torch.Tensor:
        weights = get_shape_module(model, MultitaskShapeModule).task_weight[feature, :, task]
        return weights[0] * subnet(feature, 0) + weights[1] * subnet(feature, 1)

    expected = torch.stack(
        [torch.cat([shape_function(f, t) for t in range(3)], dim=1) for f in range(2)], dim=1
    )
    assert objects_are_allclose(model(x).contributions, expected, atol=1e-6)


def test_multitask_nam_feature_dropout_drops_all_the_tasks() -> None:
    torch.manual_seed(0)
    model = MultitaskNAM(Schema.numeric(10), Regression(3), hidden_sizes=(4,), term_dropout=0.5)
    dropped = model(torch.ones(20, 10)).contributions == 0
    assert objects_are_equal(dropped.all(dim=2), dropped.any(dim=2))


def test_multitask_nam_num_subnets_too_small() -> None:
    with pytest.raises(ValueError, match="num_subnets"):
        MultitaskNAM(Schema.numeric(2), Regression(2), num_subnets=0)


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
    model = (
        NAM(Schema.numeric(num_features), Regression(num_outputs), hidden_sizes=(4,))
        .to(device)
        .train(mode)
    )
    output = model(torch.ones(batch_size, num_features, device=device))
    assert output.outputs.shape == (batch_size, num_outputs)
    assert output.contributions.shape == (batch_size, num_features, num_outputs)
    assert output.outputs.dtype == torch.float32
    assert output.outputs.device == torch.device(device)


####################################################
#     Tests for the dimensions of MultitaskNAM     #
####################################################


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("batch_size", SIZES)
@pytest.mark.parametrize("num_features", SIZES)
@pytest.mark.parametrize("num_outputs", SIZES)
@pytest.mark.parametrize("num_subnets", SIZES)
@pytest.mark.parametrize("mode", [True, False])
def test_multitask_nam_dimensions(
    *,
    device: str,
    batch_size: int,
    num_features: int,
    num_outputs: int,
    num_subnets: int,
    mode: bool,
) -> None:
    model = (
        MultitaskNAM(
            Schema.numeric(num_features),
            Regression(num_outputs),
            num_subnets=num_subnets,
            hidden_sizes=(4,),
        )
        .to(device)
        .train(mode)
    )
    output = model(torch.ones(batch_size, num_features, device=device))
    assert output.outputs.shape == (batch_size, num_outputs)
    assert output.contributions.shape == (batch_size, num_features, num_outputs)
    assert output.outputs.dtype == torch.float32
    assert output.outputs.device == torch.device(device)


####################################
#     Tests for NAM with pairs     #
####################################


def test_nam_pairs_terms() -> None:
    assert NAM(Schema.numeric(3), Regression(), pairs="all", hidden_sizes=(4,)).terms == (
        (0,),
        (1,),
        (2,),
        (0, 1),
        (0, 2),
        (1, 2),
    )


def test_nam_pairs_selected_pairs() -> None:
    model = NAM(Schema.numeric(3), Regression(), pairs=[(2, 0)], hidden_sizes=(4,))
    assert model.pairs == ((2, 0),)
    assert model.terms == ((0,), (1,), (2,), (2, 0))


@pytest.mark.parametrize("pairs", [(), []])
def test_nam_pairs_without_pair(pairs: list) -> None:
    model = NAM(Schema.numeric(1), Regression(), pairs=pairs, hidden_sizes=(4,))
    assert len(model.blocks) == 1
    assert model(torch.zeros(2, 1)).contributions.shape == (2, 1, 1)


def test_nam_pairs_pair_index_is_not_saved() -> None:
    assert (
        "pair_index"
        not in NAM(Schema.numeric(3), Regression(), pairs="all", hidden_sizes=(4,)).state_dict()
    )


def _plain_mlp(model: NAM, name: str, term: int, in_features: int) -> nn.Sequential:
    r"""Build a plain PyTorch MLP with the weights of one term."""
    params = dict(model.named_parameters())
    first, last = nn.Linear(in_features, 4), nn.Linear(4, 1, bias=False)
    with torch.no_grad():
        first.weight.copy_(params[f"{name}.layers.0.weight"][term].T)
        first.bias.copy_(params[f"{name}.layers.0.bias"][term])
        last.weight.copy_(params[f"{name}.layers.3.weight"][term].T)
    return nn.Sequential(first, nn.ReLU(), last)


def test_nam_pairs_equals_separate_networks() -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(3), Regression(), pairs=[(0, 2), (2, 1)], hidden_sizes=(4,))
    x = torch.rand(6, 3, generator=make_generator()) * 2 - 1
    mains = [_plain_mlp(model, "blocks.0.shape_module", i, 1)(x[:, [i]]) for i in range(3)]
    pairs = [
        _plain_mlp(model, "blocks.1.shape_module", 0, 2)(x[:, [0, 2]]),
        _plain_mlp(model, "blocks.1.shape_module", 1, 2)(x[:, [2, 1]]),
    ]
    assert objects_are_allclose(
        model(x).contributions, torch.stack(mains + pairs, dim=1), atol=1e-6
    )


@pytest.mark.parametrize("device", get_available_devices())
def test_nam_pairs_device(device: str) -> None:
    model = NAM(Schema.numeric(3), Regression(), pairs="all", hidden_sizes=(4,)).to(device)
    assert model(torch.zeros(2, 3, device=device)).outputs.device == torch.device(device)


def test_nam_pairs_does_not_mutate_the_pairs_argument() -> None:
    pairs = [(0, 1)]
    NAM(Schema.numeric(2), Regression(), pairs=pairs, hidden_sizes=(4,))
    assert objects_are_equal(pairs, [(0, 1)])


def test_nam_pairs_invalid_pair() -> None:
    with pytest.raises(ValueError, match=r"two different features"):
        NAM(Schema.numeric(3), Regression(), pairs=[(1, 1)])


######################################################
#     Tests for the dimensions of NAM with pairs     #
######################################################


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("batch_size", SIZES)
@pytest.mark.parametrize("num_features", SIZES)
@pytest.mark.parametrize("num_outputs", SIZES)
@pytest.mark.parametrize("mode", [True, False])
def test_nam_pairs_dimensions(
    *, device: str, batch_size: int, num_features: int, num_outputs: int, mode: bool
) -> None:
    model = (
        NAM(Schema.numeric(num_features), Regression(num_outputs), pairs="all", hidden_sizes=(4,))
        .to(device)
        .train(mode)
    )
    output = model(torch.ones(batch_size, num_features, device=device))
    assert output.outputs.shape == (batch_size, num_outputs)
    assert output.contributions.shape == (
        batch_size,
        num_features + num_features * (num_features - 1) // 2,
        num_outputs,
    )
    assert output.outputs.dtype == torch.float32
    assert output.outputs.device == torch.device(device)


def test_nam_pairs_all_is_not_the_default() -> None:
    assert NAM(Schema.numeric(3), Regression(), hidden_sizes=(4,)).pairs == ()


def test_nam_pairs_all() -> None:
    assert NAM(Schema.numeric(3), Regression(), pairs="all", hidden_sizes=(4,)).pairs == (
        (0, 1),
        (0, 2),
        (1, 2),
    )


def test_nam_pairs_unknown_string() -> None:
    with pytest.raises(ValueError, match=r"pairs"):
        NAM(Schema.numeric(3), Regression(), pairs="some", hidden_sizes=(4,))
