from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.imports import MissingPackageError

from tests.conftest import matplotlib_available, matplotlib_not_available
from tests.helpers import make_generator
from xainam.explain import shape_curves
from xainam.models import NAM
from xainam.plot import plot_shape_curves
from xainam.plot.shape import _compute_density
from xainam.utils.imports import is_matplotlib_available

if is_matplotlib_available():
    from matplotlib import pyplot as plt

if TYPE_CHECKING:
    from collections.abc import Generator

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
    model = NAM(num_features, num_outputs, hidden_sizes=(4,))
    model.center(_data(num_features))
    return model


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
    model.center(torch.zeros(4, 2))
    with pytest.raises(ValueError, match=r"no main effect"):
        plot_shape_curves(model, torch.zeros(4, 2))


@matplotlib_available
def test_plot_shape_curves_invalid_num_bins() -> None:
    with pytest.raises(ValueError, match=r"num_bins"):
        plot_shape_curves(_model(2), _data(2), num_bins=0)


@matplotlib_available
def test_plot_shape_curves_not_centered() -> None:
    with pytest.raises(RuntimeError, match=r"not centered"):
        plot_shape_curves(NAM(2), _data(2))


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
