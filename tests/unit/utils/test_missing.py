from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from xainam.utils.missing import compute_observed_range

############################################
#     Tests for compute_observed_range     #
############################################


def test_compute_observed_range_ignores_nan() -> None:
    data = torch.tensor([[1.0, torch.nan], [torch.nan, 5.0], [3.0, -5.0]])
    low, high = compute_observed_range(data)
    assert objects_are_equal(low, torch.tensor([1.0, -5.0]))
    assert objects_are_equal(high, torch.tensor([3.0, 5.0]))


def test_compute_observed_range_feature_without_value() -> None:
    with pytest.raises(ValueError, match=r"The features \[1\] have no observed value"):
        compute_observed_range(torch.tensor([[1.0, torch.nan]]))
