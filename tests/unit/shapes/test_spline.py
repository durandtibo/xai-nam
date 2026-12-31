from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices
from torch import nn

from tests.helpers import make_generator
from xainam.shapes import SplineShapeModule


def _make(out_features: int = 1, **kwargs: Any) -> SplineShapeModule:
    torch.manual_seed(0)
    return SplineShapeModule(2, out_features, num_knots=5, **kwargs)


def _natural_spline(knots: torch.Tensor, values: torch.Tensor, x: float) -> torch.Tensor:
    r"""Evaluate the natural cubic spline through the points, from the
    linear system of the coefficients of all its cubic pieces."""
    n = len(knots) - 1
    matrix = torch.zeros(4 * n, 4 * n, dtype=torch.double)
    target = torch.zeros(4 * n, dtype=torch.double)
    rows = iter(range(4 * n))
    for i in range(n):
        h = knots[i + 1] - knots[i]
        row = next(rows)
        matrix[row, 4 * i] = 1
        target[row] = values[i]
        row = next(rows)
        matrix[row, 4 * i : 4 * i + 4] = torch.stack([h**0, h, h**2, h**3])
        target[row] = values[i + 1]
        if i < n - 1:
            row = next(rows)
            matrix[row, 4 * i + 1 : 4 * i + 4] = torch.stack([h**0, 2 * h, 3 * h**2])
            matrix[row, 4 * (i + 1) + 1] = -1
            row = next(rows)
            matrix[row, 4 * i + 2 : 4 * i + 4] = torch.stack([2 * h**0, 6 * h])
            matrix[row, 4 * (i + 1) + 2] = -2
    matrix[next(rows), 2] = 2
    h = knots[-1] - knots[-2]
    matrix[next(rows), -2:] = torch.stack([2 * h**0, 6 * h])
    a, b, c, d = torch.linalg.solve(matrix, target).reshape(n, 4).unbind(dim=1)
    i = max(0, min(n - 1, int((knots <= x).sum()) - 1))
    if x < knots[0]:
        return a[0] + b[0] * (x - knots[0])
    if x > knots[-1]:
        slope = b[-1] + 2 * c[-1] * h + 3 * d[-1] * h**2
        return values[-1] + slope * (x - knots[-1])
    t = x - knots[i]
    return a[i] + b[i] * t + c[i] * t**2 + d[i] * t**3


#######################################
#     Tests for SplineShapeModule     #
#######################################


def test_spline_shape_module_parameter_shapes() -> None:
    module = _make(out_features=3)
    assert module.knots.shape == (2, 5)
    assert module.coefficients.shape == (2, 5, 3)


def test_spline_shape_module_initial_knots_are_evenly_spaced() -> None:
    module = _make(domain=(0.0, 2.0))
    assert objects_are_equal(module.knots[1].detach(), torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0]))


def test_spline_shape_module_initial_coefficients_are_bounded() -> None:
    assert _make(out_features=4).coefficients.abs().amax() <= 0.4472135955


@pytest.mark.parametrize(("learnable", "count"), [(True, 2), (False, 1)])
def test_spline_shape_module_learnable_knots(learnable: bool, count: int) -> None:
    module = _make(learnable_knots=learnable)
    assert len(list(module.parameters())) == count


@pytest.mark.parametrize("learnable", [True, False])
def test_spline_shape_module_weights_are_the_coefficients(learnable: bool) -> None:
    module = _make(learnable_knots=learnable)
    [(parameter, _)] = module.weights()
    assert parameter is module.coefficients


def test_spline_shape_module_structural_parameters_are_the_knots() -> None:
    module = _make()
    parameters = module.structural_parameters()
    assert len(parameters) == 1
    assert parameters[0] is module.knots


def test_spline_shape_module_fixed_knots_are_not_parameters() -> None:
    assert _make(learnable_knots=False).structural_parameters() == []


def test_spline_shape_module_fixed_knots_are_in_the_state_dict() -> None:
    assert "knots" in _make(learnable_knots=False).state_dict()


@pytest.mark.parametrize("x", [-1.5, -1.0, -0.8, -0.1, 0.25, 0.9, 1.0, 1.7])
def test_spline_shape_module_equals_natural_cubic_spline(x: float) -> None:
    module = _make().double()
    knots = torch.tensor([-1.0, -0.6, 0.1, 0.3, 1.0], dtype=torch.double)
    values = torch.tensor([0.5, -1.0, 2.0, 0.0, 1.0], dtype=torch.double)
    with torch.no_grad():
        module.knots.copy_(knots.expand(2, -1))
        module.coefficients.copy_(values.expand(2, -1).unsqueeze(-1))
    output = module(torch.full((1, 2, 1), x, dtype=torch.double))
    assert output[0, 1, 0].item() == pytest.approx(_natural_spline(knots, values, x).item())


def test_spline_shape_module_sorts_the_knots() -> None:
    module = _make()
    with torch.no_grad():
        module.knots.copy_(torch.tensor([1.0, -1.0, 0.0, 0.5, -0.5]).expand(2, -1))
    assert objects_are_allclose(module.sorted_knots()[0], torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0]))


def test_spline_shape_module_separates_identical_knots() -> None:
    module = _make()
    with torch.no_grad():
        module.knots.zero_()
    assert objects_are_allclose(
        module.sorted_knots()[0], torch.tensor([0.0, 0.001, 0.002, 0.003, 0.004])
    )


def test_spline_shape_module_identical_knots_give_finite_outputs() -> None:
    module = _make()
    with torch.no_grad():
        module.knots.zero_()
    assert torch.isfinite(module(torch.zeros(1, 2, 1))).all()


def test_spline_shape_module_roughness_of_a_line_is_zero() -> None:
    module = _make()
    with torch.no_grad():
        module.coefficients.copy_(3 * module.knots.unsqueeze(-1) + 1)
    assert objects_are_allclose(module.roughness(), torch.zeros(2, 1), atol=1e-5)


def test_spline_shape_module_roughness_equals_the_integral() -> None:
    module = _make().double()
    grid = torch.linspace(-1.0, 1.0, 20001, dtype=torch.double)
    x = grid.reshape(-1, 1, 1).expand(-1, 2, 1)
    values = module(x)[:, 0, 0].detach()
    second = values.diff().diff() / (grid[1] - grid[0]) ** 2
    integral = torch.trapezoid(second**2, grid[1:-1])
    assert module.roughness()[0, 0].item() == pytest.approx(integral.item(), rel=1e-2)


def test_spline_shape_module_knots_get_a_gradient() -> None:
    module = _make()
    module(torch.rand(8, 2, 1, generator=make_generator())).sum().backward()
    assert module.knots.grad is not None
    assert module.knots.grad.abs().sum() > 0


def test_spline_shape_module_reset_parameters() -> None:
    module = _make()
    with torch.no_grad():
        module.knots.zero_()
    module.reset_parameters()
    assert objects_are_equal(module.knots.detach(), torch.linspace(-1, 1, 5).expand(2, -1))


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_spline_shape_module_output_dtype(dtype: torch.dtype) -> None:
    module = _make().to(dtype)
    assert module(torch.zeros(1, 2, 1, dtype=dtype)).dtype == dtype


@pytest.mark.parametrize("device", get_available_devices())
def test_spline_shape_module_device(device: str) -> None:
    module = _make().to(device)
    assert module(torch.zeros(2, 2, 1, device=device)).device == torch.device(device)


def test_spline_shape_module_extra_repr() -> None:
    assert "num_knots=5" in repr(_make())


def test_spline_shape_module_is_a_module() -> None:
    assert isinstance(_make(), nn.Module)


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"num_knots": 2}, ValueError, r"num_knots"),
        ({"num_knots": 3.0}, TypeError, r"num_knots"),
        ({"domain": (1.0, 1.0)}, ValueError, r"domain"),
        ({"domain": (0.0, float("inf"))}, ValueError, r"domain"),
        ({"learnable_knots": 1}, TypeError, r"learnable_knots"),
    ],
)
def test_spline_shape_module_invalid_argument(
    kwargs: dict, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        SplineShapeModule(2, 1, **kwargs)


def test_spline_shape_module_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected an input of shape"):
        _make()(torch.zeros(2, 3, 1))


def test_spline_shape_module_initialize() -> None:
    module = SplineShapeModule(1, 1, num_knots=3)
    module.initialize(torch.tensor([[[0.0]], [[1.0]], [[4.0]]]))
    assert objects_are_equal(module.knots.detach(), torch.tensor([[0.0, 1.0, 4.0]]))


@pytest.mark.parametrize(
    "data", [torch.zeros(3, 1), torch.full((3, 1, 1), float("nan")), torch.zeros(3, 2, 1)]
)
def test_spline_shape_module_initialize_invalid_data(data: torch.Tensor) -> None:
    with pytest.raises(ValueError, match=r"shape"):
        SplineShapeModule(1, 1).initialize(data)


##############################################
#     Tests for SplineShapeModule._solve     #
##############################################


def test_solve_natural_spline() -> None:
    module = SplineShapeModule(1, 1, num_knots=3)
    knots = torch.tensor([[0.0, 1.0, 2.0]])
    second, differences, curvature = module._solve(knots, torch.tensor([[[0.0], [1.0], [0.0]]]))
    # The second derivative is zero at both ends.
    assert objects_are_allclose(second, torch.tensor([[[0.0], [-3.0], [0.0]]]))
    assert objects_are_equal(differences, torch.tensor([[[-2.0]]]))
    assert objects_are_allclose(curvature, torch.tensor([[[-3.0]]]))


def test_solve_straight_line_has_no_curvature() -> None:
    module = SplineShapeModule(1, 1, num_knots=4)
    knots = torch.tensor([[0.0, 1.0, 3.0, 4.0]])
    second, _, _ = module._solve(knots, knots.unsqueeze(-1) * 2.0)
    assert objects_are_equal(second, torch.zeros(1, 4, 1))


def test_spline_select_keeps_the_outputs_of_the_terms() -> None:
    torch.manual_seed(0)
    module = SplineShapeModule(3, 2, num_knots=4)
    x = torch.rand(8, 3, 1, generator=torch.Generator().manual_seed(1))
    module.initialize(x)
    module.eval()
    selected = module.select(torch.tensor([2, 0]))
    assert objects_are_allclose(selected(x[:, [2, 0]]), module(x)[:, [2, 0]])


def test_spline_select_does_not_change_the_module() -> None:
    torch.manual_seed(0)
    module = SplineShapeModule(3, 2, num_knots=4)
    selected = module.select(torch.tensor([1]))
    assert selected.num_terms == 1
    assert module.num_terms == 3


##############################################
#     Tests for SplineShapeModule.config     #
##############################################


def test_spline_config() -> None:
    assert SplineShapeModule(2, 1, num_knots=4, learnable_knots=False).config() == {
        "num_terms": 2,
        "out_features": 1,
        "num_knots": 4,
        "domain": [-1.0, 1.0],
        "learnable_knots": False,
    }
