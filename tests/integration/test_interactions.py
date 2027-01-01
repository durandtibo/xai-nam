from __future__ import annotations

import torch

from tests.conftest import matplotlib_available
from tests.helpers import as_table, make_generator
from xainam.data import Schema
from xainam.models import NAM
from xainam.plot import plot_shape_curves
from xainam.tasks import Regression
from xainam.utils.imports import is_matplotlib_available

if is_matplotlib_available():
    from matplotlib import pyplot as plt

#######################################
#     Tests for pairwise models     #
#######################################


@matplotlib_available
def test_plot_shape_curves_of_a_pairwise_model_shows_the_main_effects() -> None:
    data = torch.rand(10, 3, generator=make_generator())
    model = NAM(Schema.numeric(3), Regression(), pairs="all", hidden_sizes=(4,))
    figure = plot_shape_curves(model, as_table(model, data))
    plt.close(figure)
    assert len(figure.axes) == 3
