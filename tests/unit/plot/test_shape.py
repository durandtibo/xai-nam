from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.imports import MissingPackageError

from tests.conftest import matplotlib_available, matplotlib_not_available
from tests.helpers import make_generator, make_missing_data, make_missing_model
from xainam.data import MinMaxScaler
from xainam.explain import shape_curves
from xainam.models import NAM
from xainam.plot import plot_shape_curves, plot_shape_surfaces
from xainam.plot.shape import _compute_density
from xainam.utils.imports import is_matplotlib_available

if is_matplotlib_available():
    from matplotlib import pyplot as plt

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

#######################################
#     Tests for plot_shape_curves     #
#######################################


@pytest.fixture(autouse=True)
def _close_figures() -> Generator[None]:
    yield
    if is_matplotlib_available():
        plt.close("all")


def _data(num_features: int = 4) -> torch.Tensor:
    return torch.rand(20, num_features, generator=make_generator())


def _model(num_features: int = 4, num_outputs: int = 1) -> NAM:
    torch.manual_seed(0)
    return NAM(num_features, num_outputs, hidden_sizes=(4,))


@matplotlib_not_available
def test_plot_shape_curves_without_matplotlib() -> None:
    with pytest.raises(MissingPackageError, match=r"'matplotlib' package is required"):
        plot_shape_curves(_model(), _data())


def test_plot_shape_curves_checks_matplotlib() -> None:
    with (
        patch(
            "xainam.plot.shape.check_matplotlib",
            side_effect=MissingPackageError("missing matplotlib"),
        ),
        pytest.raises(MissingPackageError, match=r"missing matplotlib"),
    ):
        plot_shape_curves(_model(), _data())


@matplotlib_available
@pytest.mark.parametrize("num_features", [1, 2, 3, 4, 7])
def test_plot_shape_curves_one_panel_per_feature(num_features: int) -> None:
    figure = plot_shape_curves(_model(num_features), _data(num_features))
    assert len(figure.axes) == num_features


@matplotlib_available
def test_plot_shape_curves_default_titles() -> None:
    figure = plot_shape_curves(_model(2), _data(2))
    assert [ax.get_title() for ax in figure.axes] == ["feature 0", "feature 1"]


@matplotlib_available
def test_plot_shape_curves_feature_names() -> None:
    figure = plot_shape_curves(_model(2), _data(2), feature_names=["age", "income"])
    assert [ax.get_title() for ax in figure.axes] == ["age", "income"]


@matplotlib_available
def test_plot_shape_curves_line_is_the_shape_curve() -> None:
    model = _model(2)
    figure = plot_shape_curves(model, _data(2), num_points=5)
    curve = shape_curves(model, _data(2), num_points=5)[1]
    line = figure.axes[1].lines[0]
    assert objects_are_allclose(
        torch.as_tensor(line.get_xydata()),
        torch.stack([curve.x, curve.y[:, 0]], dim=1).double(),
    )


@matplotlib_available
def test_plot_shape_curves_one_line_per_output() -> None:
    figure = plot_shape_curves(_model(2, 3), _data(2))
    assert [len(ax.lines) for ax in figure.axes] == [3, 3]


@matplotlib_available
def test_plot_shape_curves_density_bars() -> None:
    figure = plot_shape_curves(_model(2), _data(2), num_bins=7)
    assert [len(ax.patches) for ax in figure.axes] == [7, 7]


@matplotlib_available
def test_plot_shape_curves_wrong_number_of_names() -> None:
    with pytest.raises(ValueError, match=r"Expected 2 feature names but received 1"):
        plot_shape_curves(_model(2), _data(2), feature_names=["a"])


@matplotlib_available
def test_plot_shape_curves_without_main_effect() -> None:
    model = NAM(2, hidden_sizes=(4,))
    model.terms = ((0, 1), (1, 0))
    with pytest.raises(ValueError, match=r"no main effect"):
        plot_shape_curves(model, torch.zeros(4, 2))


@matplotlib_available
def test_plot_shape_curves_invalid_num_bins() -> None:
    with pytest.raises(ValueError, match=r"num_bins"):
        plot_shape_curves(_model(2), _data(2), num_bins=0)


@matplotlib_available
######################################
#     Tests for _compute_density     #
######################################


def test_compute_density() -> None:
    assert objects_are_equal(
        _compute_density(torch.tensor([0.0, 0.0, 0.0, 0.0, 2.0]), 2),
        ([0.0, 1.0, 2.0], [1.0, 0.25]),
    )


def test_compute_density_constant_values() -> None:
    edges, density = _compute_density(torch.ones(3), 2)
    assert len(edges) == 3
    assert max(density) == 1.0


def test_compute_density_ignores_missing_values() -> None:
    edges, density = _compute_density(torch.tensor([0.0, torch.nan, 1.0, 1.0]), num_bins=2)
    assert edges == [0.0, 0.5, 1.0]
    assert density == [0.5, 1.0]


@matplotlib_available
def test_plot_shape_curves_with_a_scaler() -> None:
    scaler = MinMaxScaler(2).fit(torch.tensor([[0.0, 10.0], [4.0, 30.0]]))
    data = scaler(torch.tensor([[0.0, 10.0], [4.0, 30.0]]))
    figure = plot_shape_curves(_model(2), data, num_points=3, scaler=scaler)
    line = figure.axes[1].get_lines()[0]
    assert objects_are_allclose(
        torch.tensor(line.get_xdata()), torch.tensor([10.0, 20.0, 30.0]).double()
    )


#########################################
#     Tests for plot_shape_surfaces     #
#########################################


def _pair_model(num_outputs: int = 1) -> NAM:
    torch.manual_seed(0)
    return NAM(3, num_outputs, pairs=[(0, 1), (1, 2)], hidden_sizes=(4,))


@matplotlib_not_available
def test_plot_shape_surfaces_without_matplotlib() -> None:
    with pytest.raises(MissingPackageError, match=r"'matplotlib' package is required"):
        plot_shape_surfaces(_pair_model(), _data(3))


@matplotlib_available
def test_plot_shape_surfaces_one_panel_per_pair() -> None:
    figure = plot_shape_surfaces(_pair_model(), _data(3), num_points=4)
    panels = [axes for axes in figure.axes if axes.get_xlabel()]
    assert [axes.get_xlabel() for axes in panels] == ["feature 0", "feature 1"]
    assert [axes.get_ylabel() for axes in panels] == ["feature 1", "feature 2"]


@matplotlib_available
def test_plot_shape_surfaces_one_panel_per_output() -> None:
    figure = plot_shape_surfaces(_pair_model(2), _data(3), terms=[(0, 1)], num_points=4)
    assert [axes.get_title() for axes in figure.axes if axes.get_xlabel()] == [
        "output 0",
        "output 1",
    ]


@matplotlib_available
def test_plot_shape_surfaces_feature_names_and_scaler() -> None:
    raw = torch.tensor([[0.0, 10.0, 1.0], [4.0, 30.0, 2.0]])
    scaler = MinMaxScaler(3).fit(raw)
    figure = plot_shape_surfaces(
        _pair_model(),
        scaler(raw),
        terms=[(0, 1)],
        feature_names=["a", "b", "c"],
        num_points=3,
        scaler=scaler,
    )
    assert figure.axes[0].get_xlabel() == "a"
    assert figure.axes[0].get_ylabel() == "b"
    low, high = figure.axes[0].get_ylim()
    assert (low, high) == pytest.approx((5.0, 35.0))


@matplotlib_available
def test_plot_shape_surfaces_of_a_constant_zero_term() -> None:
    model = _pair_model()
    model.switch_off([3], _data(3))
    with torch.no_grad():
        model.constants.zero_()
    figure = plot_shape_surfaces(model, _data(3), terms=[(0, 1)], num_points=3)
    assert figure.axes[0].collections[0].get_clim() == (-1.0, 1.0)


@matplotlib_available
def test_plot_shape_surfaces_without_pair() -> None:
    with pytest.raises(ValueError, match=r"There is no pair to plot"):
        plot_shape_surfaces(_model(2), _data(2))


@matplotlib_available
def test_plot_shape_surfaces_wrong_number_of_names() -> None:
    with pytest.raises(ValueError, match=r"Expected 3 feature names"):
        plot_shape_surfaces(_pair_model(), _data(3), feature_names=["a"])


@matplotlib_available
def test_plot_shape_surfaces_removes_the_empty_panels() -> None:
    figure = plot_shape_surfaces(_pair_model(2), _data(3), num_points=3)
    assert len([axes for axes in figure.axes if axes.get_xlabel()]) == 4
    # Four panels and their color bars, without the two empty panels of the grid.
    assert len(figure.axes) == 8


@matplotlib_available
def test_plot_shape_curves_missing_line() -> None:
    torch.manual_seed(0)
    model = NAM(2, hidden_sizes=(4,), missing_values=True)
    figure = plot_shape_curves(model, _data(2))
    assert [line.get_linestyle() for line in figure.axes[0].lines] == ["-", "--"]


@matplotlib_available
def test_plot_shape_curves_missing_line_value() -> None:
    torch.manual_seed(0)
    model = NAM(2, hidden_sizes=(4,), missing_values=True)
    figure = plot_shape_curves(model, _data(2))
    curve = shape_curves(model, _data(2))[0]
    assert curve.missing_effect is not None
    ydata = torch.as_tensor(figure.axes[0].lines[1].get_ydata(), dtype=curve.missing_effect.dtype)
    assert objects_are_equal(ydata, curve.missing_effect.repeat(2))


#################################################
#     Tests for the masks of missing values     #
#################################################


@matplotlib_available
@pytest.mark.parametrize("function", [plot_shape_curves, plot_shape_surfaces])
def test_plot_gives_the_mask_to_the_model(function: Callable) -> None:
    model = NAM(num_features=2, pairs="all", hidden_sizes=(4,))
    x = torch.rand(8, 2, generator=make_generator())
    with pytest.raises(ValueError, match=r"does not handle missing values"):
        function(model, x, missing=torch.zeros(8, 2, dtype=torch.bool))


@matplotlib_available
@pytest.mark.parametrize("function", [plot_shape_curves, plot_shape_surfaces])
def test_plot_with_mask(function: Callable) -> None:
    x, missing = make_missing_data()
    figure = function(make_missing_model(pairs="all"), x, missing=missing)
    assert figure.axes


##########################################
#     Tests for the plots of the std     #
##########################################


def _samples(x: torch.Tensor, num_terms: int) -> torch.Tensor:
    return torch.stack(
        [torch.zeros(len(x), num_terms, 1), x[:, :1].expand(-1, num_terms)[..., None]]
    )


@matplotlib_available
def test_plot_shape_curves_draws_a_band_with_samples() -> None:
    figure = plot_shape_curves(_model(2), _data(2), samples=lambda x: _samples(x, 2))
    assert len(figure.axes[0].collections) == 1


@matplotlib_available
def test_plot_shape_curves_has_no_band_without_samples() -> None:
    assert len(plot_shape_curves(_model(2), _data(2)).axes[0].collections) == 0


@matplotlib_available
def test_plot_shape_surfaces_adds_a_std_panel_with_samples() -> None:
    model = NAM(num_features=2, pairs=[(0, 1)], hidden_sizes=(4,))
    figure = plot_shape_surfaces(model, _data(2), num_points=4, samples=lambda x: _samples(x, 3))
    assert [axes.get_title() for axes in figure.axes if axes.get_xlabel()] == [
        "",
        "standard deviation",
    ]
