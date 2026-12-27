from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from tests.helpers import get_shape_module, make_generator
from xainam.models import GPNAM
from xainam.shapes import FourierShapeModule


def _make(num_outputs: int = 1) -> GPNAM:
    torch.manual_seed(0)
    return GPNAM(2, num_outputs, num_frequencies=3).double()


def _data(num_outputs: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    generator = make_generator()
    x = torch.rand(20, 2, generator=generator, dtype=torch.double)
    return x, torch.rand(20, num_outputs, generator=generator, dtype=torch.double)


###########################
#     Tests for GPNAM     #
###########################


def test_gp_nam_contributions_equal_the_shape_module() -> None:
    model = _make(num_outputs=2)
    x, _ = _data()
    assert objects_are_equal(
        model(x).contributions, get_shape_module(model, FourierShapeModule)(x.unsqueeze(-1))
    )


@pytest.mark.parametrize("num_outputs", [1, 3])
@pytest.mark.parametrize("regularization", [0.1, 1.0])
def test_gp_nam_fit_ridge_solves_the_normal_equations(
    num_outputs: int, regularization: float
) -> None:
    model = _make(num_outputs)
    x, y = _data(num_outputs)
    model.fit_ridge(x, y, regularization=regularization)
    # At the minimum, the gradient of the ridge objective is zero.
    loss = (model(x).prediction - y).square().sum() + regularization * (
        model.bias.square().sum()
        + get_shape_module(model, FourierShapeModule).weight.square().sum()
    )
    gradients = torch.autograd.grad(
        loss, [model.bias, get_shape_module(model, FourierShapeModule).weight]
    )
    assert objects_are_allclose(
        list(gradients), [torch.zeros_like(g) for g in gradients], atol=1e-10
    )


def test_gp_nam_fit_ridge_accounts_for_the_constants_of_inactive_terms() -> None:
    model = _make()
    x, y = _data()
    model.switch_off([0], x)
    with torch.no_grad():
        model.constants[0] = 0.0
    model.fit_ridge(x, y)
    expected = model(x).prediction.detach()
    other = _make()
    other.switch_off([0], x)
    with torch.no_grad():
        other.constants[0] = 2.0
    other.fit_ridge(x, y + 2.0)
    assert objects_are_allclose(other(x).prediction.detach(), expected + 2.0, atol=1e-8)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gp_nam_fit_ridge_keeps_the_dtype_of_the_model(dtype: torch.dtype) -> None:
    model = _make().to(dtype)
    x, y = _data()
    model.fit_ridge(x.to(dtype), y.to(dtype))
    assert model.bias.dtype == dtype
    assert get_shape_module(model, FourierShapeModule).weight.dtype == dtype


def test_gp_nam_fit_ridge_does_not_change_the_inputs() -> None:
    x, y = _data()
    expected_x, expected_y = x.clone(), y.clone()
    _make().fit_ridge(x, y)
    assert objects_are_equal(x, expected_x)
    assert objects_are_equal(y, expected_y)


@pytest.mark.parametrize(
    ("data_shape", "target_shape"),
    [((5, 3), (5, 1)), ((5, 2), (4, 1)), ((5, 2), (5,)), ((0, 2), (0, 1)), ((2,), (1, 1))],
)
def test_gp_nam_fit_ridge_invalid_shapes(data_shape: tuple, target_shape: tuple) -> None:
    with pytest.raises(ValueError, match=r"shape"):
        _make().fit_ridge(torch.zeros(data_shape), torch.zeros(target_shape))


@pytest.mark.parametrize("regularization", [0.0, -1.0, float("nan")])
def test_gp_nam_fit_ridge_invalid_regularization(regularization: float) -> None:
    with pytest.raises(ValueError, match=r"regularization"):
        _make().fit_ridge(*_data(), regularization=regularization)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_gp_nam_fit_ridge_non_finite_data(value: float) -> None:
    model = _make()
    weight = get_shape_module(model, FourierShapeModule).weight.detach().clone()
    x, y = _data()
    x[0, 0] = value
    with pytest.raises(ValueError, match=r"finite data and targets"):
        model.fit_ridge(x, y)
    assert objects_are_equal(get_shape_module(model, FourierShapeModule).weight.detach(), weight)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_gp_nam_fit_ridge_non_finite_targets(value: float) -> None:
    model = _make()
    x, y = _data()
    y[0, 0] = value
    with pytest.raises(ValueError, match=r"finite data and targets"):
        model.fit_ridge(x, y)
    assert objects_are_equal(model.bias.detach(), torch.zeros(1, dtype=torch.double))


def test_gp_nam_fit_ridge_keeps_the_weights_of_inactive_terms() -> None:
    model = _make()
    weight = get_shape_module(model, FourierShapeModule).weight[0].detach().clone()
    model.switch_off([0], _data()[0])
    model.fit_ridge(*_data())
    assert objects_are_equal(get_shape_module(model, FourierShapeModule).weight[0].detach(), weight)


@pytest.mark.parametrize("num_outputs", [1, 2])
def test_gp_nam_fit_ridge_solves_the_normal_equations_of_the_active_terms(
    num_outputs: int,
) -> None:
    model = _make(num_outputs)
    x, y = _data(num_outputs)
    model.switch_off([0], x)
    model.fit_ridge(x, y)
    # At the minimum, the gradient of the ridge objective of the active term is zero.
    loss = (model(x).prediction - y).square().sum() + (
        model.bias.square().sum()
        + get_shape_module(model, FourierShapeModule).weight[1].square().sum()
    )
    loss.backward()
    assert model.bias.grad is not None
    assert get_shape_module(model, FourierShapeModule).weight.grad is not None
    assert objects_are_allclose(model.bias.grad, torch.zeros_like(model.bias), atol=1e-8, rtol=0.0)
    assert objects_are_allclose(
        get_shape_module(model, FourierShapeModule).weight.grad,
        torch.zeros_like(get_shape_module(model, FourierShapeModule).weight),
        atol=1e-8,
        rtol=0.0,
    )


def test_gp_nam_fit_ridge_without_active_term() -> None:
    model = _make()
    x = torch.zeros(3, 2, dtype=torch.double)
    model.switch_off([0, 1], x)
    with torch.no_grad():
        model.constants.zero_()
    model.fit_ridge(x, torch.tensor([[1.0], [2.0], [5.0]], dtype=torch.double))
    # The bias is regularized: 8 / (3 + 1).
    assert objects_are_allclose(model.bias.detach(), torch.tensor([2.0], dtype=torch.double))


def test_gp_nam_term_parameters() -> None:
    [(parameter, terms)] = _make().term_parameters()
    assert parameter.shape == (2, 3, 1)
    assert terms.tolist() == [0, 1]


def test_gp_nam_invalid_num_features() -> None:
    with pytest.raises(ValueError, match=r"num_features"):
        GPNAM(0)


def test_gp_nam_fourier_module() -> None:
    model = _make()
    assert model._fourier_module() is model.get_submodule("blocks.0.shape_module")
