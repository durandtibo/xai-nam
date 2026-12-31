from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices
from torch import nn

from tests.helpers import SIZES, make_generator
from xainam.shapes import BasisShapeModule


def _make(out_features: int = 1, **kwargs: Any) -> BasisShapeModule:
    torch.manual_seed(0)
    return BasisShapeModule(3, 1, out_features, num_bases=4, hidden_sizes=(8,), **kwargs)


######################################
#     Tests for BasisShapeModule     #
######################################


def test_basis_shape_module_parameter_shapes() -> None:
    module = _make(out_features=2)
    assert module.coefficients.shape == (3, 4)
    assert module.output_weight.shape == (3, 2)


def test_basis_shape_module_single_output_has_no_output_weight() -> None:
    assert _make().output_weight is None


@pytest.mark.parametrize(
    ("batch_norm", "count"),
    [(True, 2), (False, 0)],
)
def test_basis_shape_module_batch_norm(batch_norm: bool, count: int) -> None:
    module = _make(batch_norm=batch_norm)
    assert sum(isinstance(layer, nn.BatchNorm1d) for layer in module.basis) == count


@pytest.mark.parametrize("out_features", [1, 3])
def test_basis_shape_module_equals_weighted_sum_of_bases(out_features: int) -> None:
    module = _make(out_features).eval()
    x = torch.rand(5, 3, 1, generator=make_generator())
    # The reference evaluates the shared network on each term separately.
    terms = [module.basis(x[:, t]) @ module.coefficients[t] for t in range(3)]
    expected = torch.stack(terms, dim=1).unsqueeze(-1)
    if out_features > 1:
        expected = expected * module.output_weight
    assert objects_are_allclose(module(x), expected)


@pytest.mark.parametrize("batch_size", [1, 5])
def test_basis_shape_module_forward_shape(batch_size: int) -> None:
    assert _make(out_features=2)(torch.zeros(batch_size, 3, 1)).shape == (batch_size, 3, 2)


def test_basis_shape_module_basis_dropout_in_training_mode() -> None:
    module = _make(basis_dropout=0.5)
    x = torch.rand(8, 3, 1, generator=make_generator())
    torch.manual_seed(1)
    first = module(x)
    torch.manual_seed(2)
    assert not torch.allclose(module(x), first)


def test_basis_shape_module_eval_mode_is_deterministic() -> None:
    module = _make(dropout=0.5, basis_dropout=0.5).eval()
    x = torch.ones(2, 3, 1)
    assert objects_are_equal(module(x), module(x))


@pytest.mark.parametrize("device", get_available_devices())
def test_basis_shape_module_device(device: str) -> None:
    module = _make(out_features=2).to(device)
    assert module(torch.zeros(2, 3, 1, device=device)).device == torch.device(device)


def test_basis_shape_module_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"shape"):
        _make()(torch.zeros(2, 4, 1))


@pytest.mark.parametrize("name", ["num_terms", "in_features", "out_features", "num_bases"])
def test_basis_shape_module_size_too_small(name: str) -> None:
    kwargs: dict[str, Any] = {"num_terms": 2, "in_features": 1, "out_features": 1} | {name: 0}
    with pytest.raises(ValueError, match=name):
        BasisShapeModule(**kwargs)


def test_basis_shape_module_hidden_size_too_small() -> None:
    with pytest.raises(ValueError, match=r"hidden_sizes"):
        BasisShapeModule(2, 1, 1, hidden_sizes=(0,))


@pytest.mark.parametrize("name", ["dropout", "basis_dropout"])
@pytest.mark.parametrize("value", [-0.1, 1.0])
def test_basis_shape_module_invalid_probability(name: str, value: float) -> None:
    kwargs: dict[str, Any] = {name: value}
    with pytest.raises(ValueError, match=name):
        BasisShapeModule(2, 1, 1, **kwargs)


def test_basis_shape_module_invalid_batch_norm() -> None:
    kwargs: dict[str, Any] = {"batch_norm": 1}
    with pytest.raises(TypeError, match=r"batch_norm"):
        BasisShapeModule(2, 1, 1, **kwargs)


def test_basis_shape_module_reset_parameters_is_seeded() -> None:
    module = _make(out_features=2)
    torch.manual_seed(1)
    module.reset_parameters()
    first = {key: value.clone() for key, value in module.state_dict().items()}
    torch.manual_seed(1)
    module.reset_parameters()
    assert objects_are_equal(dict(module.state_dict()), first)


@pytest.mark.parametrize(("name", "bound"), [("coefficients", 0.1), ("output_weight", 0.25)])
def test_basis_shape_module_reset_weights_bounds(name: str, bound: float) -> None:
    torch.manual_seed(0)
    module = BasisShapeModule(16, 1, 8, num_bases=100, hidden_sizes=())
    module._reset_weights()
    value = dict(module.named_parameters())[name].abs().max().item()
    # The bounds are 1 / sqrt(100) and 1 / sqrt(16).
    assert 0.9 * bound < value <= bound


@pytest.mark.parametrize(("out_features", "count"), [(1, 1), (2, 2)])
def test_basis_shape_module_weights(out_features: int, count: int) -> None:
    parameters = _make(out_features).weights()
    assert [len(p) for p, _ in parameters] == [3] * count


########################################################
#     Tests for the dimensions of BasisShapeModule     #
########################################################


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("batch_size", SIZES)
@pytest.mark.parametrize("num_terms", SIZES)
@pytest.mark.parametrize("in_features", SIZES)
@pytest.mark.parametrize("out_features", SIZES)
@pytest.mark.parametrize("mode", [True, False])
def test_basis_shape_module_dimensions(
    *, device: str, batch_size: int, num_terms: int, in_features: int, out_features: int, mode: bool
) -> None:
    module = BasisShapeModule(
        num_terms, in_features, out_features, num_bases=4, hidden_sizes=(4,), batch_norm=False
    )
    module = module.to(device).train(mode)
    output = module(torch.ones(batch_size, num_terms, in_features, device=device))
    assert output.shape == (batch_size, num_terms, out_features)
    assert output.dtype == torch.float32
    assert output.device == torch.device(device)


def test_basis_shape_module_batch_norm_single_value_in_eval_mode() -> None:
    module = BasisShapeModule(1, 1, 2, num_bases=4, hidden_sizes=(4,)).eval()
    assert module(torch.ones(1, 1, 1)).shape == (1, 1, 2)


def test_basis_shape_module_batch_norm_single_value_in_training_mode() -> None:
    module = BasisShapeModule(1, 1, 2, num_bases=4, hidden_sizes=(4,))
    with pytest.raises(ValueError, match=r"Expected more than 1 value per channel"):
        module(torch.ones(1, 1, 1))


@pytest.mark.parametrize(("batch_size", "num_terms"), [(1, 2), (2, 1)])
def test_basis_shape_module_batch_norm_two_values_in_training_mode(
    batch_size: int, num_terms: int
) -> None:
    module = BasisShapeModule(num_terms, 1, 2, num_bases=4, hidden_sizes=(4,))
    assert module(torch.ones(batch_size, num_terms, 1)).shape == (batch_size, num_terms, 2)


def test_basis_select_keeps_the_outputs_of_the_terms() -> None:
    torch.manual_seed(0)
    module = BasisShapeModule(3, 1, 2, num_bases=4, hidden_sizes=(4,))
    x = torch.rand(8, 3, 1, generator=torch.Generator().manual_seed(1))
    module.initialize(x)
    module.eval()
    selected = module.select(torch.tensor([2, 0]))
    assert objects_are_allclose(selected(x[:, [2, 0]]), module(x)[:, [2, 0]])


def test_basis_select_does_not_change_the_module() -> None:
    torch.manual_seed(0)
    module = BasisShapeModule(3, 1, 2, num_bases=4, hidden_sizes=(4,))
    selected = module.select(torch.tensor([1]))
    assert selected.num_terms == 1
    assert module.num_terms == 3


#############################################
#     Tests for BasisShapeModule.config     #
#############################################


def test_basis_config() -> None:
    assert BasisShapeModule(
        2, 1, 1, num_bases=3, hidden_sizes=(4,), basis_dropout=0.5
    ).config() == {
        "num_terms": 2,
        "in_features": 1,
        "out_features": 1,
        "num_bases": 3,
        "hidden_sizes": [4],
        "dropout": 0.0,
        "basis_dropout": 0.5,
        "batch_norm": True,
    }
