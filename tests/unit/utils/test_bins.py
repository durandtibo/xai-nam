from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from xainam.utils.bins import compute_bin_edges

#######################################
#     Tests for compute_bin_edges     #
#######################################


@pytest.mark.parametrize(
    ("values", "num_bins", "expected"),
    [
        ([3.0, 1.0, 1.0, 2.0], 3, [1.5, 2.5]),
        ([1.0, 1.0, 1.0, 1.0], 3, []),
        ([1.0], 3, []),
        ([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], 4, [2.0, 4.0, 6.0]),
        ([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0], 2, [0.0]),
    ],
)
def test_compute_bin_edges(values: list[float], num_bins: int, expected: list[float]) -> None:
    edges = compute_bin_edges(torch.tensor(values), num_bins)
    assert objects_are_equal(edges, torch.tensor(expected, dtype=torch.float32))


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [
        (torch.float16, torch.float32),
        (torch.float64, torch.float64),
        (torch.long, torch.float32),
    ],
)
def test_compute_bin_edges_dtype(dtype: torch.dtype, expected: torch.dtype) -> None:
    assert compute_bin_edges(torch.tensor([0, 1, 2], dtype=dtype), num_bins=2).dtype == expected


def test_compute_bin_edges_does_not_change_the_values() -> None:
    values = torch.tensor([2.0, 0.0, 1.0])
    compute_bin_edges(values, num_bins=2)
    assert objects_are_equal(values, torch.tensor([2.0, 0.0, 1.0]))
