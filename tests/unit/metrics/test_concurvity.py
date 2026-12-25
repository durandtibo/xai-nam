from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from xainam.metrics import concurvity

################################
#     Tests for concurvity     #
################################


def test_concurvity_identical_terms() -> None:
    x = torch.tensor([1.0, 2.0, 4.0])
    assert objects_are_allclose(
        concurvity(torch.stack([x, x], dim=1).unsqueeze(-1)), torch.tensor(1.0)
    )


def test_concurvity_uncorrelated_terms() -> None:
    x = torch.tensor([-1.0, 0.0, 1.0])
    assert objects_are_allclose(
        concurvity(torch.stack([x, x**2], dim=1).unsqueeze(-1)), torch.tensor(0.0)
    )


def test_concurvity_of_a_nan_term_is_nan() -> None:
    contributions = torch.tensor([[[1.0], [1.0]], [[float("nan")], [2.0]], [[3.0], [3.0]]])
    assert concurvity(contributions).isnan()


def test_concurvity_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected contributions of shape"):
        concurvity(torch.zeros(3, 2))
