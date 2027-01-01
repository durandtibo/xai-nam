from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from tests.helpers import as_table, get_shape_module, make_generator
from xainam.data import Schema
from xainam.models import GPNAM, NAM
from xainam.shapes import FourierShapeModule
from xainam.tasks import Binary, Regression
from xainam.training import fit_ridge


def _make(num_outputs: int = 1, *, nullable: bool = False) -> GPNAM:
    torch.manual_seed(0)
    model = GPNAM(Schema.numeric(2, nullable=nullable), Regression(num_outputs), num_frequencies=3)
    return model.double()


def _data(num_outputs: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    generator = make_generator()
    x = torch.rand(20, 2, generator=generator, dtype=torch.double)
    return x, torch.rand(20, num_outputs, generator=generator, dtype=torch.double)


def _missing() -> torch.Tensor:
    return torch.rand(20, 2, generator=make_generator(1)) < 0.3


def _masked_data(num_outputs: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    x, y = _data(num_outputs)
    return x.masked_fill(_missing(), torch.nan), y


def _objective_gradients(model: GPNAM, x: torch.Tensor, y: torch.Tensor) -> list[torch.Tensor]:
    assert model.missing_effects is not None
    parameters = [model.bias, model.linear_weight(), model.missing_effects]
    penalty = sum(parameter.square().sum() for parameter in parameters[1:])
    loss = (model(x).outputs - y).square().sum() + 0.5 * penalty
    return list(torch.autograd.grad(loss, parameters))


###############################
#     Tests for fit_ridge     #
###############################


@pytest.mark.parametrize("num_outputs", [1, 3])
@pytest.mark.parametrize("regularization", [0.1, 1.0])
def test_fit_ridge_solves_the_normal_equations(num_outputs: int, regularization: float) -> None:
    model = _make(num_outputs)
    x, y = _data(num_outputs)
    fit_ridge(model, as_table(model, x, y), regularization=regularization)
    # At the minimum, the gradient of the ridge objective is zero.
    loss = (model(x).outputs - y).square().sum() + regularization * (
        get_shape_module(model, FourierShapeModule).weight.square().sum()
    )
    gradients = torch.autograd.grad(
        loss, [model.bias, get_shape_module(model, FourierShapeModule).weight]
    )
    assert objects_are_allclose(
        list(gradients), [torch.zeros_like(g) for g in gradients], atol=1e-10
    )


def test_fit_ridge_accounts_for_the_constants_of_inactive_terms() -> None:
    model = _make()
    x, y = _data()
    model.switch_off([0], as_table(model, x))
    with torch.no_grad():
        model.constants[0] = 0.0
    fit_ridge(model, as_table(model, x, y))
    expected = model(x).outputs.detach()
    other = _make()
    other.switch_off([0], as_table(other, x))
    with torch.no_grad():
        other.constants[0] = 2.0
    fit_ridge(other, as_table(other, x, y + 2.0))
    assert objects_are_allclose(other(x).outputs.detach(), expected + 2.0, atol=1e-8)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fit_ridge_keeps_the_dtype_of_the_model(dtype: torch.dtype) -> None:
    model = _make().to(dtype)
    x, y = _data()
    fit_ridge(model, as_table(model, x.to(dtype), y.to(dtype)))
    assert model.bias.dtype == dtype
    assert get_shape_module(model, FourierShapeModule).weight.dtype == dtype


def test_fit_ridge_does_not_change_the_inputs() -> None:
    x, y = _data()
    expected_x, expected_y = x.clone(), y.clone()
    fit_ridge(_make(), as_table(_make(), x, y))
    assert objects_are_equal(x, expected_x)
    assert objects_are_equal(y, expected_y)


@pytest.mark.parametrize(
    ("data_shape", "target_shape"),
    [((5, 3), (5, 1)), ((5, 2), (4, 1)), ((5, 2), (5,)), ((0, 2), (0, 1)), ((2,), (1, 1))],
)
def test_fit_ridge_invalid_shapes(data_shape: tuple, target_shape: tuple) -> None:
    with pytest.raises(ValueError, match=r"features.ndim|number of|target.ndim|Expected"):
        fit_ridge(_make(), as_table(_make(), torch.zeros(data_shape), torch.zeros(target_shape)))


@pytest.mark.parametrize("regularization", [0.0, -1.0, float("nan")])
def test_fit_ridge_invalid_regularization(regularization: float) -> None:
    with pytest.raises(ValueError, match=r"regularization"):
        fit_ridge(_make(), as_table(_make(), *_data()), regularization=regularization)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_fit_ridge_non_finite_data(value: float) -> None:
    model = _make()
    weight = get_shape_module(model, FourierShapeModule).weight.detach().clone()
    x, y = _data()
    x[0, 0] = value
    with pytest.raises(ValueError, match=r"is not nullable|infinite values"):
        fit_ridge(model, as_table(model, x, y))
    assert objects_are_equal(get_shape_module(model, FourierShapeModule).weight.detach(), weight)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_fit_ridge_non_finite_targets(value: float) -> None:
    model = _make()
    x, y = _data()
    y[0, 0] = value
    with pytest.raises(ValueError, match=r"finite targets"):
        fit_ridge(model, as_table(model, x, y))
    assert objects_are_equal(model.bias.detach(), torch.zeros(1, dtype=torch.double))


def test_fit_ridge_keeps_the_weights_of_inactive_terms() -> None:
    model = _make()
    weight = get_shape_module(model, FourierShapeModule).weight[0].detach().clone()
    model.switch_off([0], as_table(model, _data()[0]))
    fit_ridge(model, as_table(model, *_data()))
    assert objects_are_equal(get_shape_module(model, FourierShapeModule).weight[0].detach(), weight)


@pytest.mark.parametrize("num_outputs", [1, 2])
def test_fit_ridge_solves_the_normal_equations_of_the_active_terms(
    num_outputs: int,
) -> None:
    model = _make(num_outputs)
    x, y = _data(num_outputs)
    model.switch_off([0], as_table(model, x))
    fit_ridge(model, as_table(model, x, y))
    # At the minimum, the gradient of the ridge objective of the active term is zero.
    loss = (model(x).outputs - y).square().sum() + (
        get_shape_module(model, FourierShapeModule).weight[1].square().sum()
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


def test_fit_ridge_without_active_term() -> None:
    model = _make()
    x = torch.zeros(3, 2, dtype=torch.double)
    model.switch_off([0, 1], as_table(model, x))
    with torch.no_grad():
        model.constants.zero_()
    fit_ridge(model, as_table(model, x, torch.tensor([[1.0], [2.0], [5.0]], dtype=torch.double)))
    # The bias is not regularized: it is the mean of the targets.
    assert objects_are_allclose(
        model.bias.detach(), torch.tensor([2.6666666666666665], dtype=torch.double)
    )


@pytest.mark.parametrize("regularization", [1.0, 100.0])
def test_fit_ridge_moves_the_predictions_with_the_target(regularization: float) -> None:
    model, shifted = _make(), _make()
    x, y = _data()
    fit_ridge(model, as_table(model, x, y), regularization=regularization)
    fit_ridge(shifted, as_table(shifted, x, y + 1000.0), regularization=regularization)
    assert objects_are_allclose(
        shifted(x).outputs.detach(), model(x).outputs.detach() + 1000.0, atol=1e-8
    )


@pytest.mark.parametrize("num_outputs", [1, 2])
def test_fit_ridge_with_missing_values_is_a_stationary_point(num_outputs: int) -> None:
    model = _make(num_outputs, nullable=True)
    x, y = _masked_data(num_outputs)
    fit_ridge(model, as_table(model, x, y), regularization=0.5)
    gradients = _objective_gradients(model, x, y)
    assert objects_are_allclose(
        gradients, [torch.zeros_like(g) for g in gradients], atol=1e-12, rtol=0.0
    )


def test_fit_ridge_without_missing_values_sets_the_missing_values_to_zero() -> None:
    model = _make(nullable=True)
    assert model.missing_effects is not None
    with torch.no_grad():
        model.missing_effects.fill_(1.0)
    fit_ridge(model, as_table(model, *_data()))
    assert objects_are_allclose(
        model.missing_effects.detach(), torch.zeros(2, 1, dtype=torch.double)
    )


def test_fit_ridge_keeps_the_missing_values_of_inactive_terms() -> None:
    model = _make(nullable=True)
    assert model.missing_effects is not None
    model.switch_off([0], as_table(model, _data()[0]))
    with torch.no_grad():
        model.missing_effects.fill_(1.0)
    fit_ridge(model, as_table(model, *_masked_data()))
    assert model.missing_effects[0].item() == 1.0


def test_fit_ridge_model_without_linear_features() -> None:
    with pytest.raises(TypeError, match=r"model must be an instance of .*GPNAM"):
        fit_ridge(NAM(Schema.numeric(2), Regression()), as_table(Schema.numeric(2), *_data()))


def test_fit_ridge_initializes_the_model() -> None:
    model = _make()
    x, y = _data()
    fit_ridge(model, as_table(model, x, y))
    assert objects_are_allclose(model.scaler.data_range, x.amax(dim=0) - x.amin(dim=0))


def test_fit_ridge_keeps_the_scaling_of_an_initialized_model() -> None:
    model = _make()
    x, y = _data()
    model.initialize(as_table(model, 2 * x))
    fit_ridge(model, as_table(model, x, y))
    assert objects_are_allclose(model.scaler.data_range, 2 * (x.amax(dim=0) - x.amin(dim=0)))


def test_fit_ridge_needs_a_regression() -> None:
    model = GPNAM(Schema.numeric(2), Binary(), num_frequencies=3)
    with pytest.raises(TypeError, match=r"model\.task"):
        fit_ridge(model, as_table(model, torch.zeros(4, 2), torch.zeros(4, 1)))


##################################
#     Tests for the weights      #
##################################


def test_fit_ridge_weight_two_is_the_row_twice() -> None:
    x, y = _data()
    weight = torch.ones(20)
    weight[0] = 2.0
    weighted, repeated = _make(), _make()
    fit_ridge(weighted, as_table(weighted, x, y, weight))
    rows = torch.cat([torch.arange(20), torch.tensor([0])])
    fit_ridge(repeated, as_table(repeated, x[rows], y[rows]))
    assert objects_are_allclose(
        get_shape_module(weighted, FourierShapeModule).weight,
        get_shape_module(repeated, FourierShapeModule).weight,
        atol=1e-6,
    )
