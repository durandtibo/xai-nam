from __future__ import annotations

import pytest
import torch

from xainam.explain.utils import check_explainable
from xainam.models import NAM

#######################################
#     Tests for check_explainable     #
#######################################


def _model() -> NAM:
    model = NAM(2, hidden_sizes=(4,))
    model.center(torch.zeros(3, 2))
    return model


def test_check_explainable() -> None:
    assert check_explainable(_model(), torch.zeros(3, 2)) is None


def test_check_explainable_not_centered() -> None:
    with pytest.raises(RuntimeError, match=r"not centered"):
        check_explainable(NAM(2), torch.zeros(3, 2))


@pytest.mark.parametrize("shape", [(2,), (0, 2), (2, 3, 2)])
def test_check_explainable_wrong_number_of_samples(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"Expected data of shape"):
        check_explainable(_model(), torch.zeros(shape))


def test_check_explainable_wrong_number_of_features() -> None:
    with pytest.raises(ValueError, match=r"Expected an input of shape"):
        check_explainable(_model(), torch.zeros(3, 3))
