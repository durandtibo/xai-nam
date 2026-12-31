from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import SIZES, make_generator
from xainam.nn import GroupedExU, GroupedLinear, ReLUn, VariationalGroupedLinear
from xainam.shapes import MLPShapeModule
from xainam.shapes.mlp import _linear_layer_from_config, _linear_layer_to_config

if TYPE_CHECKING:
    from collections.abc import Callable

####################################
#     Tests for MLPShapeModule     #
####################################


def test_mlp_shape_module_hidden_sizes_stored_as_tuple() -> None:
    assert MLPShapeModule(2, 1, 1, hidden_sizes=[4, 3]).hidden_sizes == (4, 3)


def test_mlp_shape_module_relu_layers() -> None:
    module = MLPShapeModule(2, 1, 1, hidden_sizes=(4, 3))
    assert [type(layer) for layer in module.layers] == [
        GroupedLinear,
        torch.nn.ReLU,
        torch.nn.Dropout,
        GroupedLinear,
        torch.nn.ReLU,
        torch.nn.Dropout,
        GroupedLinear,
    ]


def test_mlp_shape_module_exu_is_only_the_first_layer() -> None:
    module = MLPShapeModule(2, 1, 1, hidden_sizes=(4, 3), activation="exu")
    assert [type(layer) for layer in module.layers] == [
        GroupedExU,
        ReLUn,
        torch.nn.Dropout,
        GroupedLinear,
        torch.nn.ReLU,
        torch.nn.Dropout,
        GroupedLinear,
    ]


def test_mlp_shape_module_output_layer_has_no_bias() -> None:
    assert MLPShapeModule(2, 1, 1, hidden_sizes=(4,)).layers[-1].bias is None


def test_mlp_shape_module_no_hidden_layer_is_linear() -> None:
    module = MLPShapeModule(2, 3, 4, hidden_sizes=())
    assert objects_are_equal(module(torch.zeros(5, 2, 3)), torch.zeros(5, 2, 4))


@pytest.mark.parametrize("activation", ["relu", "exu"])
@pytest.mark.parametrize(("in_features", "out_features"), [(1, 1), (2, 3)])
def test_mlp_shape_module_forward_shape(
    activation: str, in_features: int, out_features: int
) -> None:
    module = MLPShapeModule(3, in_features, out_features, hidden_sizes=(4,), activation=activation)
    assert module(torch.zeros(5, 3, in_features)).shape == (5, 3, out_features)


def test_mlp_shape_module_terms_are_independent() -> None:
    torch.manual_seed(0)
    module = MLPShapeModule(3, 1, 1, hidden_sizes=(4,))
    x = torch.rand(5, 3, 1, generator=make_generator())
    changed = x.clone()
    changed[:, 1] += 1.0
    difference = (module(changed) - module(x)).abs().sum(dim=(0, 2))
    assert objects_are_equal(difference > 0, torch.tensor([False, True, False]))


@pytest.mark.parametrize("activation", ["relu", "exu"])
def test_mlp_shape_module_equals_separate_networks(activation: str) -> None:
    torch.manual_seed(0)
    module = MLPShapeModule(2, 1, 1, hidden_sizes=(4, 3), activation=activation)
    params = dict(module.named_parameters())
    x = torch.rand(5, 2, 1, generator=make_generator())

    def network(g: int) -> torch.Tensor:
        h = x[:, g]
        if activation == "exu":
            h = (
                ((h[..., None] - params["layers.0.bias"][g]) * params["layers.0.weight"][g].exp())
                .sum(dim=1)
                .clamp(0, 1)
            )
        else:
            h = torch.relu(h @ params["layers.0.weight"][g] + params["layers.0.bias"][g])
        h = torch.relu(h @ params["layers.3.weight"][g] + params["layers.3.bias"][g])
        return h @ params["layers.6.weight"][g]

    assert objects_are_allclose(module(x), torch.stack([network(0), network(1)], dim=1))


def test_mlp_shape_module_dropout_in_training_mode() -> None:
    torch.manual_seed(0)
    module = MLPShapeModule(2, 1, 1, hidden_sizes=(32,), dropout=0.5)
    x = torch.ones(4, 2, 1)
    assert not objects_are_equal(module(x), module(x))


def test_mlp_shape_module_no_dropout_in_eval_mode() -> None:
    torch.manual_seed(0)
    module = MLPShapeModule(2, 1, 1, hidden_sizes=(32,), dropout=0.5).eval()
    x = torch.ones(4, 2, 1)
    assert objects_are_equal(module(x), module(x))


@pytest.mark.parametrize("device", get_available_devices())
def test_mlp_shape_module_device(device: str) -> None:
    module = MLPShapeModule(2, 1, 1, hidden_sizes=(4,), activation="exu").to(device)
    assert module(torch.zeros(3, 2, 1, device=device)).device == torch.device(device)


def test_mlp_shape_module_forward_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected an input of shape \(\*, 2, 1\)"):
        MLPShapeModule(2, 1, 1)(torch.zeros(3, 2))


def test_mlp_shape_module_invalid_activation() -> None:
    with pytest.raises(ValueError, match=r"activation"):
        MLPShapeModule(2, 1, 1, activation="tanh")


def test_mlp_shape_module_exu_without_hidden_layer() -> None:
    with pytest.raises(ValueError, match=r"requires at least one hidden layer"):
        MLPShapeModule(2, 1, 1, hidden_sizes=(), activation="exu")


@pytest.mark.parametrize("dropout", [-0.1, 1.0])
def test_mlp_shape_module_invalid_dropout(dropout: float) -> None:
    with pytest.raises(ValueError, match=r"dropout"):
        MLPShapeModule(2, 1, 1, dropout=dropout)


def test_mlp_shape_module_invalid_hidden_size() -> None:
    with pytest.raises(ValueError, match=r"hidden_sizes"):
        MLPShapeModule(2, 1, 1, hidden_sizes=(4, 0))


@pytest.mark.parametrize("name", ["num_terms", "in_features", "out_features"])
def test_mlp_shape_module_size_too_small(name: str) -> None:
    kwargs: dict[str, Any] = {"num_terms": 2, "in_features": 1, "out_features": 1} | {name: 0}
    with pytest.raises(ValueError, match=name):
        MLPShapeModule(**kwargs)


def test_mlp_shape_module_reset_parameters() -> None:
    torch.manual_seed(0)
    module = MLPShapeModule(2, 1, 1, hidden_sizes=(4,), activation="exu")
    before = {name: value.clone() for name, value in module.state_dict().items()}
    module.reset_parameters()
    assert not objects_are_equal(module.state_dict(), before)


######################################################
#     Tests for the dimensions of MLPShapeModule     #
######################################################


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("batch_size", SIZES)
@pytest.mark.parametrize("num_terms", SIZES)
@pytest.mark.parametrize("in_features", SIZES)
@pytest.mark.parametrize("out_features", SIZES)
@pytest.mark.parametrize("mode", [True, False])
def test_mlp_shape_module_dimensions(
    *, device: str, batch_size: int, num_terms: int, in_features: int, out_features: int, mode: bool
) -> None:
    module = MLPShapeModule(num_terms, in_features, out_features, hidden_sizes=(4,))
    module = module.to(device).train(mode)
    output = module(torch.ones(batch_size, num_terms, in_features, device=device))
    assert output.shape == (batch_size, num_terms, out_features)
    assert output.dtype == torch.float32
    assert output.device == torch.device(device)


def test_mlp_shape_module_linear_layer() -> None:
    module = MLPShapeModule(
        3, 1, 1, hidden_sizes=(4,), activation="exu", linear_layer=VariationalGroupedLinear
    )
    assert isinstance(module.layers[0], GroupedExU)
    assert isinstance(module.layers[3], VariationalGroupedLinear)


def test_mlp_select_keeps_the_outputs_of_the_terms() -> None:
    torch.manual_seed(0)
    module = MLPShapeModule(3, 2, 2, hidden_sizes=(4,))
    x = torch.rand(8, 3, 2, generator=torch.Generator().manual_seed(1))
    module.initialize(x)
    module.eval()
    selected = module.select(torch.tensor([2, 0]))
    assert objects_are_allclose(selected(x[:, [2, 0]]), module(x)[:, [2, 0]])


def test_mlp_select_does_not_change_the_module() -> None:
    torch.manual_seed(0)
    module = MLPShapeModule(3, 2, 2, hidden_sizes=(4,))
    selected = module.select(torch.tensor([1]))
    assert selected.num_terms == 1
    assert module.num_terms == 3


###########################################
#     Tests for MLPShapeModule.config     #
###########################################


def test_mlp_config() -> None:
    assert MLPShapeModule(2, 1, 1, hidden_sizes=(4,), dropout=0.5).config() == {
        "num_terms": 2,
        "in_features": 1,
        "out_features": 1,
        "hidden_sizes": [4],
        "activation": "relu",
        "dropout": 0.5,
        "linear_layer": None,
    }


def test_mlp_config_variational_linear_layer() -> None:
    linear_layer = partial(VariationalGroupedLinear, prior_std=2.0)
    module = MLPShapeModule(2, 1, 1, hidden_sizes=(4,), linear_layer=linear_layer)
    assert module.config()["linear_layer"] == {"prior_std": 2.0}


def test_mlp_config_unknown_linear_layer() -> None:
    module = MLPShapeModule(2, 1, 1, hidden_sizes=(4,), linear_layer=partial(GroupedLinear))
    with pytest.raises(TypeError, match=r"cannot be saved in a configuration"):
        module.config()


def test_mlp_from_config_variational_linear_layer() -> None:
    linear_layer = partial(VariationalGroupedLinear, prior_std=2.0)
    config = MLPShapeModule(2, 1, 1, hidden_sizes=(4,), linear_layer=linear_layer).config()
    layer = MLPShapeModule.from_config(config).layers[0]
    assert isinstance(layer, VariationalGroupedLinear)
    assert layer.prior_std == 2.0


@pytest.mark.parametrize("linear_layer", [GroupedLinear, partial(VariationalGroupedLinear)])
def test_linear_layer_config_round_trip(linear_layer: Callable[..., GroupedLinear]) -> None:
    config = _linear_layer_to_config(linear_layer)
    assert _linear_layer_to_config(_linear_layer_from_config(config)) == config


def test_linear_layer_to_config_positional_arguments() -> None:
    with pytest.raises(TypeError, match=r"cannot be saved in a configuration"):
        _linear_layer_to_config(partial(VariationalGroupedLinear, 1))
