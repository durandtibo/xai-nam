from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import ComputedModel, make_generator, make_missing_data, make_missing_model
from xainam.data import MinMaxScaler
from xainam.explain import ShapeCurve, ShapeSurface, shape_curves, shape_surfaces
from xainam.explain.shape import (
    _compute_grid,
    _compute_missing_effects,
    _compute_missing_line,
    _compute_std,
    _find_pairs,
)
from xainam.models import NAM, NATT, Ensemble

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from xainam.models import AdditiveModel

##################################
#     Tests for shape_curves     #
##################################


class _Product(ComputedModel):
    def __init__(self, terms: Sequence[Sequence[int]]) -> None:
        super().__init__(2, terms)

    def _compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return torch.stack([input[:, list(t)].prod(dim=1) for t in self.terms], dim=1)[..., None]


def _data() -> torch.Tensor:
    return torch.tensor([[-1.0, 0.0], [1.0, 2.0]])


def _raw_data() -> torch.Tensor:
    return torch.tensor([[0.0, 10.0], [4.0, 30.0]])


def test_shape_curves_values() -> None:
    model = _Product([(1,), (0,)])
    curves = shape_curves(model, _data(), num_points=3)
    assert objects_are_equal(
        [(c.feature, c.x, c.y) for c in curves],
        [
            (1, torch.tensor([0.0, 1.0, 2.0]), torch.tensor([[-1.0], [0.0], [1.0]])),
            (0, torch.tensor([-1.0, 0.0, 1.0]), torch.tensor([[-1.0], [0.0], [1.0]])),
        ],
    )


def test_shape_curves_match_the_contributions() -> None:
    torch.manual_seed(0)
    model = NAM(3, 2, hidden_sizes=(4,), dropout=0.5)
    data = torch.rand(10, 3, generator=make_generator())
    curve = shape_curves(model, data, num_points=4)[1]
    inputs = torch.zeros(4, 3)
    inputs[:, 1] = curve.x
    model.eval()
    expected = model(inputs).contributions[:, 1] - model(data).contributions[:, 1].mean(dim=0)
    assert objects_are_allclose(curve.y, expected)


def test_shape_curves_ensemble() -> None:
    torch.manual_seed(0)
    ensemble = Ensemble([NAM(2, hidden_sizes=(4,)) for _ in range(2)])
    assert len(shape_curves(ensemble, _data())) == 2


def test_shape_curves_single_point() -> None:
    model = NAM(2, hidden_sizes=(4,))
    assert objects_are_equal(shape_curves(model, _data(), num_points=1)[0].x, torch.tensor([-1.0]))


@pytest.mark.parametrize("training", [True, False])
def test_shape_curves_restores_the_mode(training: bool) -> None:
    model = NAM(2, hidden_sizes=(4,)).train(training)
    shape_curves(model, _data())
    assert model.training is training


def test_shape_curves_keeps_the_members_in_eval_mode() -> None:
    torch.manual_seed(0)
    members = [NAM(2, hidden_sizes=(4,)).eval() for _ in range(2)]
    ensemble = Ensemble(members)
    shape_curves(ensemble, _data())
    assert not members[0].training
    assert not members[1].training


def test_shape_curves_skips_the_interaction_terms() -> None:
    model = _Product([(0, 1), (1,)])
    curves = shape_curves(model, _data(), num_points=3)
    assert objects_are_equal(
        [(c.feature, c.y) for c in curves], [(1, torch.tensor([[-1.0], [0.0], [1.0]]))]
    )


def test_shape_curves_without_main_effect() -> None:
    model = _Product([(0, 1)])
    assert shape_curves(model, _data()) == []


def test_shape_curves_without_sample() -> None:
    model = _Product([(0,)])
    with pytest.raises(ValueError, match=r"Expected features of shape"):
        shape_curves(model, torch.zeros(0, 2))


def test_shape_curves_of_a_constant_feature() -> None:
    model = _Product([(0,)])
    curve = shape_curves(model, torch.ones(3, 2), num_points=3)[0]
    assert objects_are_equal(curve.x, torch.ones(3))


def test_shape_curves_invalid_num_points() -> None:
    with pytest.raises(ValueError, match=r"num_points"):
        shape_curves(NAM(2), _data(), num_points=0)


def test_shape_curves_ignore_missing_values() -> None:
    model = NAM(num_features=1, hidden_sizes=(4,), missing_values=True)
    data = torch.tensor([[1.0], [torch.nan], [3.0]])
    curve = shape_curves(model, data, num_points=3, missing=data.isnan())[0]
    assert objects_are_equal(curve.x, torch.tensor([1.0, 2.0, 3.0]))


def test_shape_curves_with_a_scaler() -> None:
    scaler = MinMaxScaler(2).fit(torch.tensor([[0.0, 10.0], [4.0, 30.0]]))
    curves = shape_curves(_Product([(0,), (1,)]), scaler(_raw_data()), num_points=3, scaler=scaler)
    assert objects_are_allclose(curves[0].x, torch.tensor([0.0, 2.0, 4.0]))
    assert objects_are_allclose(curves[1].x, torch.tensor([10.0, 20.0, 30.0]))


def test_shape_curves_scaler_does_not_change_the_contributions() -> None:
    scaler = MinMaxScaler(2).fit(_raw_data())
    model = _Product([(0,), (1,)])
    expected = shape_curves(model, _data(), num_points=3)[0].y
    assert objects_are_equal(
        shape_curves(model, _data(), num_points=3, scaler=scaler)[0].y, expected
    )


def test_shape_curves_invalid_scaler() -> None:
    scaler: Any = object()
    with pytest.raises(TypeError, match=r"it has no inverse_transform method"):
        shape_curves(NAM(2), _data(), scaler=scaler)


####################################
#     Tests for shape_surfaces     #
####################################


def test_shape_surfaces_values() -> None:
    surface = shape_surfaces(_Product([(0, 1)]), _data(), num_points=3)[0]
    assert surface.features == (0, 1)
    assert objects_are_equal(surface.x, torch.tensor([-1.0, 0.0, 1.0]))
    assert objects_are_equal(surface.y, torch.tensor([0.0, 1.0, 2.0]))
    # The mean of the product on the data is (0 + 2) / 2 = 1.
    expected = torch.tensor([[-1.0, -2.0, -3.0], [-1.0, -1.0, -1.0], [-1.0, 0.0, 1.0]])
    assert objects_are_equal(surface.z, expected.unsqueeze(-1))


def test_shape_surfaces_skips_the_other_orders() -> None:
    surfaces = shape_surfaces(_Product([(0,), (0, 1), (1,)]), _data(), num_points=2)
    assert [surface.features for surface in surfaces] == [(0, 1)]


def test_shape_surfaces_without_pair() -> None:
    assert shape_surfaces(NAM(2), _data()) == []


def test_shape_surfaces_of_requested_terms() -> None:
    model = NAM(3, pairs="all", hidden_sizes=(4,))
    data = torch.rand(5, 3, generator=make_generator())
    surfaces = shape_surfaces(model, data, terms=[(2, 1), (0, 1)], num_points=2)
    assert [surface.features for surface in surfaces] == [(1, 2), (0, 1)]


def test_shape_surfaces_with_a_scaler() -> None:
    scaler = MinMaxScaler(2).fit(torch.tensor([[0.0, 10.0], [4.0, 30.0]]))
    model = _Product([(0, 1)])
    surface = shape_surfaces(model, scaler(_raw_data()), num_points=3, scaler=scaler)[0]
    assert objects_are_allclose(surface.x, torch.tensor([0.0, 2.0, 4.0]))
    assert objects_are_allclose(surface.y, torch.tensor([10.0, 20.0, 30.0]))


def test_shape_surfaces_does_not_change_the_data_or_the_mode() -> None:
    model = NAM(2, pairs="all", hidden_sizes=(4,), dropout=0.5)
    data = _data()
    shape_surfaces(model, data, num_points=2)
    assert objects_are_equal(data, _data())
    assert model.training


def test_shape_surfaces_requested_term_not_in_the_model() -> None:
    with pytest.raises(ValueError, match=r"\(0, 1\) is not a pair of the model"):
        shape_surfaces(NAM(2), _data(), terms=[(0, 1)])


def test_shape_surfaces_incorrect_num_points() -> None:
    with pytest.raises(ValueError, match=r"num_points"):
        shape_surfaces(NAM(2), _data(), num_points=0)


@pytest.mark.parametrize("device", get_available_devices())
def test_shape_surfaces_device_and_dtype(device: str) -> None:
    model = NAM(2, pairs="all", hidden_sizes=(4,)).to(device)
    surface = shape_surfaces(model, _data().to(device), num_points=2)[0]
    assert surface.z.shape == (2, 2, 1)
    assert surface.z.dtype == torch.float32
    assert surface.z.device == torch.device(device)


###################################
#     Tests for _compute_grid     #
###################################


def test_compute_grid() -> None:
    grid, values = _compute_grid(NAM(2), _data(), num_points=3, scaler=None)
    expected = torch.tensor([[-1.0, 0.0], [0.0, 1.0], [1.0, 2.0]])
    assert objects_are_equal(grid, expected)
    assert values is grid


def test_compute_grid_invalid_data() -> None:
    with pytest.raises(ValueError, match=r"shape"):
        _compute_grid(NAM(2), torch.zeros(3), num_points=3, scaler=None)


#################################
#     Tests for _find_pairs     #
#################################


def test_find_pairs_all() -> None:
    assert _find_pairs([(0,), (0, 1), (0, 1, 2), (2, 1)], None) == [1, 3]


def test_find_pairs_in_any_order() -> None:
    assert _find_pairs([(0, 1), (2, 1)], [(1, 2), (1, 0)]) == [1, 0]


def test_find_pairs_empty_request() -> None:
    assert _find_pairs([(0, 1)], []) == []


@pytest.mark.parametrize("term", [(0, 2), (0,), (0, 1, 2)])
def test_find_pairs_unknown_term(term: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"is not a pair of the model"):
        _find_pairs([(0,), (0, 1), (0, 1, 2)], [term])


def test_shape_curves_missing_without_missing_values() -> None:
    model = NAM(2, hidden_sizes=(4,))
    assert shape_curves(model, _data())[0].missing_effect is None


def test_shape_curves_missing_is_the_centered_contribution() -> None:
    torch.manual_seed(0)
    model = NAM(2, 3, hidden_sizes=(4,), missing_values=True)
    assert model.missing_values is not None
    with torch.no_grad():
        model.missing_values.fill_(2.0)
    expected = 2.0 - model.eval()(_data()).contributions[:, 1].mean(dim=0)
    assert objects_are_allclose(shape_curves(model, _data())[1].missing_effect, expected)


def test_shape_curves_missing_of_an_ensemble() -> None:
    torch.manual_seed(0)
    ensemble = Ensemble([NAM(2, hidden_sizes=(4,), missing_values=True) for _ in range(2)])
    assert shape_curves(ensemble, _data())[0].missing_effect is not None


def test_shape_curves_missing_of_an_ensemble_that_does_not_handle_it() -> None:
    torch.manual_seed(0)
    ensemble = Ensemble([NAM(2, hidden_sizes=(4,)) for _ in range(2)])
    assert shape_curves(ensemble, _data())[0].missing_effect is None


##############################################
#     Tests for _compute_missing_effects     #
##############################################


def test_compute_missing_effects_not_handled() -> None:
    model = NAM(2, hidden_sizes=(4,))
    assert _compute_missing_effects(model, _data(), torch.zeros(2, 1)) == [None, None]


def test_compute_missing_effects_values() -> None:
    model = NAM(2, hidden_sizes=(4,), missing_values=True)
    effects = _compute_missing_effects(model, _data(), torch.tensor([[1.0], [-2.0]]))
    assert objects_are_equal(effects, [torch.tensor([-1.0]), torch.tensor([2.0])])


#################################################
#     Tests for the masks of missing values     #
#################################################


def test_shape_curves_with_mask() -> None:
    model = make_missing_model()
    x, missing = make_missing_data()
    curves = shape_curves(model, x, missing=missing)
    assert all(torch.isfinite(curve.y).all() for curve in curves)


def test_shape_curves_gives_the_mask_to_the_model() -> None:
    model = NAM(num_features=2, hidden_sizes=(4,))
    x = torch.rand(8, 2, generator=make_generator())
    with pytest.raises(ValueError, match=r"does not handle missing values"):
        [curve.y for curve in shape_curves(model, x, missing=torch.zeros(8, 2, dtype=torch.bool))]


def test_shape_curves_mask_not_matching() -> None:
    model = make_missing_model()
    x = torch.rand(8, 2, generator=make_generator())
    with pytest.raises(ValueError, match=r"must be NaN"):
        [curve.y for curve in shape_curves(model, x, missing=torch.ones(8, 2, dtype=torch.bool))]


def test_shape_surfaces_with_mask() -> None:
    model = make_missing_model(pairs="all")
    x, missing = make_missing_data()
    surfaces = shape_surfaces(model, x, num_points=3, missing=missing)
    assert all(torch.isfinite(surface.z).all() for surface in surfaces)


def test_shape_surfaces_gives_the_mask_to_the_model() -> None:
    model = NAM(num_features=2, pairs="all", hidden_sizes=(4,))
    x = torch.rand(8, 2, generator=make_generator())
    with pytest.raises(ValueError, match=r"does not handle missing values"):
        shape_surfaces(model, x, num_points=3, missing=torch.zeros(8, 2, dtype=torch.bool))


def test_shape_surfaces_mask_not_matching() -> None:
    model = make_missing_model(pairs="all")
    x = torch.rand(8, 2, generator=make_generator())
    with pytest.raises(ValueError, match=r"must be NaN"):
        shape_surfaces(model, x, num_points=3, missing=torch.ones(8, 2, dtype=torch.bool))


def test_compute_missing_effects_of_a_model_that_handles_some_terms() -> None:
    model = NATT(2, categorical_features={1: 2}, embedding_dim=4)
    x = torch.rand(8, 2, generator=make_generator())
    # The model does not accept a mask, so no missing value can be given to it.
    assert _compute_missing_effects(model, x, torch.zeros(2, 1)) == [None, None]


def test_shape_curves_nan_without_mask() -> None:
    x, _ = make_missing_data()
    with pytest.raises(ValueError, match=r"NaN values but no mask"):
        shape_curves(make_missing_model(), x)


def _pair_data() -> torch.Tensor:
    return torch.rand(10, 3, generator=make_generator())


def _pair_models() -> list[AdditiveModel]:
    torch.manual_seed(0)
    models = [NAM(3, pairs=[(0, 2)], hidden_sizes=(4,), missing_values=True) for _ in range(3)]
    return [models[0], Ensemble(models[1:])]


@pytest.mark.parametrize("model", _pair_models(), ids=lambda model: type(model).__qualname__)
def test_shape_surfaces_missing_effects_equal_the_contributions(model: AdditiveModel) -> None:
    data = _pair_data()
    surface = shape_surfaces(model, data, num_points=3)[0]
    mean = model.eval()(data).contributions[:, 3].mean(dim=0)
    inputs = torch.stack([torch.full((3,), float("nan")), torch.zeros(3), surface.y], dim=1)
    x_missing = model(inputs, missing=torch.isnan(inputs)).contributions[:, 3] - mean
    inputs = torch.stack([surface.x, torch.zeros(3), torch.full((3,), float("nan"))], dim=1)
    y_missing = model(inputs, missing=torch.isnan(inputs)).contributions[:, 3] - mean
    inputs = torch.tensor([[float("nan"), 0.0, float("nan")]])
    both = model(inputs, missing=torch.isnan(inputs)).contributions[0, 3] - mean
    assert objects_are_allclose(surface.x_missing_effect, x_missing.detach(), atol=1e-6)
    assert objects_are_allclose(surface.y_missing_effect, y_missing.detach(), atol=1e-6)
    assert objects_are_allclose(surface.missing_effect, both.detach(), atol=1e-6)


def test_shape_surfaces_missing_effects_without_missing_values() -> None:
    surface = shape_surfaces(NAM(3, pairs=[(0, 2)], hidden_sizes=(4,)), _pair_data(), num_points=3)[
        0
    ]
    assert surface.x_missing_effect is None
    assert surface.y_missing_effect is None
    assert surface.missing_effect is None


###########################################
#     Tests for _compute_missing_line     #
###########################################


def test_compute_missing_line_does_not_change_the_grid() -> None:
    model = NAM(2, pairs="all", hidden_sizes=(4,), missing_values=True)
    grid = torch.zeros(3, 2)
    _compute_missing_line(model, grid, 2, torch.zeros(1), missing_features=(0,), batch_size=2)
    assert objects_are_equal(grid, torch.zeros(3, 2))


def test_compute_missing_line_model_without_missing_values() -> None:
    model = NAM(2, pairs="all", hidden_sizes=(4,))
    line = _compute_missing_line(
        model, torch.zeros(3, 2), 2, torch.zeros(1), missing_features=(0,), batch_size=2
    )
    assert line is None


def test_compute_missing_line_non_finite_effect() -> None:
    model = NAM(2, pairs="all", hidden_sizes=(4,), missing_values=True)
    line = _compute_missing_line(
        model,
        torch.zeros(3, 2),
        2,
        torch.full((1,), float("nan")),
        missing_features=(0,),
        batch_size=2,
    )
    assert line is None


###################################################
#     Tests for the uncertainty of the shapes     #
###################################################


class _Scaled(_Product):
    r"""A product model whose contributions are multiplied and shifted."""

    def __init__(self, scale: float, shift: float = 0.0) -> None:
        super().__init__([(0,), (0, 1)])
        self.scale = scale
        self.shift = shift

    def _compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return self.scale * super()._compute_contributions(input) + self.shift


def _ensemble(*members: AdditiveModel) -> tuple[Ensemble, dict[str, Any]]:
    ensemble = Ensemble(members)
    return ensemble, {"samples": ensemble.member_contributions}


def test_shape_curves_without_samples_has_no_std() -> None:
    assert shape_curves(_Scaled(1.0), _data())[0].std is None


def test_shape_surfaces_without_samples_has_no_std() -> None:
    assert shape_surfaces(_Scaled(1.0), _data())[0].std is None


def test_shape_curves_std() -> None:
    ensemble, kwargs = _ensemble(_Scaled(1.0), _Scaled(3.0))
    curve = shape_curves(ensemble, _data(), num_points=3, **kwargs)[0]
    assert objects_are_equal(curve.std, torch.tensor([[1.0], [0.0], [1.0]]))


def test_shape_surfaces_std() -> None:
    ensemble, kwargs = _ensemble(_Scaled(1.0), _Scaled(3.0))
    surface = shape_surfaces(ensemble, _data(), num_points=3, **kwargs)[0]
    # |x0 * x1 - 1|, as the mean of x0 * x1 over the data is 1.
    assert objects_are_equal(
        surface.std,
        torch.tensor([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0], [1.0, 0.0, 1.0]]).unsqueeze(-1),
    )


@pytest.mark.parametrize("shift", [0.0, 5.0])
def test_shape_curves_std_ignores_the_constants_of_the_members(shift: float) -> None:
    ensemble, kwargs = _ensemble(_Scaled(1.0), _Scaled(1.0, shift))
    curve = shape_curves(ensemble, _data(), num_points=3, **kwargs)[0]
    assert objects_are_equal(curve.std, torch.zeros(3, 1))


@pytest.mark.parametrize("shift", [0.0, 5.0])
def test_shape_surfaces_std_ignores_the_constants_of_the_members(shift: float) -> None:
    ensemble, kwargs = _ensemble(_Scaled(1.0), _Scaled(1.0, shift))
    surface = shape_surfaces(ensemble, _data(), num_points=3, **kwargs)[0]
    assert objects_are_equal(surface.std, torch.zeros(3, 3, 1))


def test_shape_curves_samples_do_not_change_the_curve() -> None:
    ensemble, kwargs = _ensemble(_Scaled(1.0), _Scaled(3.0))
    assert objects_are_equal(
        shape_curves(ensemble, _data(), **kwargs)[0].y, shape_curves(ensemble, _data())[0].y
    )


def test_shape_curves_samples_with_a_mask() -> None:
    model = make_missing_model()
    ensemble, kwargs = _ensemble(model, model)
    x, missing = make_missing_data()
    curve = shape_curves(ensemble, x, missing=missing, num_points=3, **kwargs)[0]
    assert objects_are_allclose(curve.std, torch.zeros(3, 1))


@pytest.mark.parametrize("function", [shape_curves, shape_surfaces])
def test_shape_functions_samples_with_a_wrong_shape(
    function: Callable[..., list[ShapeCurve] | list[ShapeSurface]],
) -> None:
    with pytest.raises(ValueError, match=r"Expected samples of shape"):
        function(_Scaled(1.0), _data(), samples=lambda x: torch.zeros(2, len(x), 1, 1))


##################################
#     Tests for _compute_std     #
##################################


def test_compute_std_calls_samples_once_with_the_data_then_the_rows() -> None:
    calls = []

    def samples(x: torch.Tensor) -> torch.Tensor:
        calls.append(x)
        return torch.zeros(2, len(x), 2, 1)

    _compute_std(_Scaled(1.0), samples, torch.ones(1, 2), _data(), missing=None)
    assert objects_are_equal(calls, [torch.tensor([[-1.0, 0.0], [1.0, 2.0], [1.0, 1.0]])])


def test_compute_std_gives_the_mask_of_the_data_and_the_rows() -> None:
    calls = []

    def samples(x: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:
        calls.append(missing)
        return torch.zeros(2, len(x), 2, 1)

    mask = torch.tensor([[True, False]])
    _compute_std(_Scaled(1.0), samples, torch.ones(1, 2), _data()[:1], missing=mask)
    assert objects_are_equal(calls, [torch.tensor([[True, False], [False, False]])])


def test_compute_std_evaluates_in_eval_mode_and_restores_the_mode() -> None:
    model = _Scaled(1.0)
    modes = []

    def samples(x: torch.Tensor) -> torch.Tensor:
        modes.append(model.training)
        return torch.zeros(2, len(x), 2, 1)

    _compute_std(model, samples, torch.ones(1, 2), _data(), missing=None)
    assert modes == [False]
    assert model.training


def test_compute_std_in_at_least_float32() -> None:
    std = _compute_std(
        _Scaled(1.0),
        lambda x: torch.zeros(1, len(x), 2, 1, dtype=torch.float16),
        torch.ones(3, 2),
        _data(),
        missing=None,
    )
    assert std.dtype == torch.float32
    assert std.shape == (3, 2, 1)
