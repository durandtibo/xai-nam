from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from xainam.metrics import rmse
from xainam.tasks import Regression

################################
#     Tests for Regression     #
################################


def test_regression_sizes() -> None:
    task = Regression(3)
    assert task.num_outputs == 3
    assert task.target_width == 3


def test_regression_initialize() -> None:
    target = torch.tensor([[1.0, 10.0], [3.0, 20.0]])
    assert objects_are_equal(Regression(2).initialize(target), torch.tensor([2.0, 15.0]))


def test_regression_loss() -> None:
    outputs = torch.tensor([[1.0, 3.0], [0.0, 0.0]])
    assert objects_are_equal(
        Regression(2).loss(outputs, torch.zeros(2, 2)), torch.tensor([5.0, 0.0])
    )


def test_regression_predict() -> None:
    outputs = torch.tensor([[1.0], [-2.0]])
    assert objects_are_equal(Regression().predict(outputs), outputs)


def test_regression_invalid_num_targets() -> None:
    with pytest.raises(ValueError, match=r"num_outputs"):
        Regression(0)


def test_regression_loss_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected a target of shape"):
        Regression().loss(torch.zeros(4, 1), torch.zeros(4))


def test_regression_metrics() -> None:
    assert objects_are_equal(Regression().metrics(), {"rmse": rmse})


def test_regression_curvature() -> None:
    assert objects_are_equal(Regression(2).curvature(torch.zeros(3, 2)), torch.ones(3, 2))
