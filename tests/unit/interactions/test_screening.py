from __future__ import annotations

from itertools import product

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import as_table, make_generator, make_missing_data
from xainam.data import Schema
from xainam.interactions import interaction_strength
from xainam.interactions.screening import _pair_strength, _quantile_bins


def _data(num_outputs: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    generator = make_generator()
    features = torch.rand(40, 3, generator=generator)
    return features, torch.randn(40, num_outputs, generator=generator)


def _brute_force(x: torch.Tensor, y: torch.Tensor, num_bins: int) -> torch.Tensor:
    r"""Fit the four quadrant means for every pair of cuts."""
    bins = _quantile_bins(x, num_bins)

    def rss(predictions: torch.Tensor) -> torch.Tensor:
        return (y.double() - predictions).square().sum()

    def fit(i: int, j: int) -> torch.Tensor:
        predictions = torch.empty_like(y, dtype=torch.float64)
        for left, down in product((True, False), repeat=2):
            mask = ((bins[:, 0] <= i) == left) & ((bins[:, 1] <= j) == down)
            if mask.any():
                predictions[mask] = y[mask].double().mean(dim=0)
        return rss(predictions)

    best = min(fit(i, j) for i, j in product(range(num_bins - 1), repeat=2))
    return rss(y.double().mean(dim=0)) - best


##########################################
#     Tests for interaction_strength     #
##########################################


@pytest.mark.parametrize("num_outputs", [1, 3])
def test_interaction_strength_equals_brute_force(num_outputs: int) -> None:
    features, residuals = _data(num_outputs)
    strength = interaction_strength(
        as_table(Schema.numeric(features.shape[1], nullable=True), features),
        residuals,
        pairs=[(0, 1)],
        num_bins=5,
    )
    expected = _brute_force(features[:, :2], residuals, 5)[None].float()
    assert objects_are_allclose(strength, expected)


def test_interaction_strength_finds_the_interaction() -> None:
    features = torch.rand(200, 4, generator=make_generator()) - 0.5
    residuals = features[:, 1:2] * features[:, 3:]
    # (1, 3) is the fifth of the six pairs.
    assert (
        interaction_strength(
            as_table(Schema.numeric(features.shape[1], nullable=True), features), residuals
        )
        .argmax()
        .item()
        == 4
    )


@pytest.mark.parametrize("rare", [0.0, 1.0])
def test_interaction_strength_of_a_rare_binary_value(rare: float) -> None:
    # One sample out of 100 has the rare value, and only it has a residual.
    binary = torch.full((100,), 1.0 - rare)
    binary[0] = rare
    residuals = torch.zeros(100, 1)
    residuals[0] = 10.0
    features = torch.stack([binary, torch.arange(100.0)], dim=1)
    strength = interaction_strength(
        as_table(Schema.numeric(features.shape[1], nullable=True), features), residuals, num_bins=4
    )
    # The rare sample is alone in its quadrant: 10^2 - 10^2 / 100 = 99.
    assert objects_are_allclose(strength, torch.tensor([99.0]))


def test_interaction_strength_of_zero_residuals() -> None:
    features, _ = _data()
    assert objects_are_equal(
        interaction_strength(
            as_table(Schema.numeric(features.shape[1], nullable=True), features), torch.zeros(40, 1)
        ),
        torch.zeros(3),
    )


def test_interaction_strength_single_sample() -> None:
    assert objects_are_equal(
        interaction_strength(
            as_table(Schema.numeric(torch.ones(1, 2).shape[1], nullable=True), torch.ones(1, 2)),
            torch.ones(1, 1),
        ),
        torch.zeros(1),
    )


def test_interaction_strength_without_pair() -> None:
    features, residuals = _data()
    assert objects_are_equal(
        interaction_strength(
            as_table(Schema.numeric(features.shape[1], nullable=True), features),
            residuals,
            pairs=[],
        ),
        torch.empty(0),
    )


def test_interaction_strength_does_not_mutate_the_inputs() -> None:
    features, residuals = _data()
    interaction_strength(
        as_table(Schema.numeric(features.shape[1], nullable=True), features), residuals
    )
    expected_features, expected_residuals = _data()
    assert objects_are_equal(features, expected_features)
    assert objects_are_equal(residuals, expected_residuals)


@pytest.mark.parametrize("device", get_available_devices())
def test_interaction_strength_device(device: str) -> None:
    features, residuals = _data()
    assert objects_are_equal(
        interaction_strength(
            as_table(
                Schema.numeric(features.to(device).shape[1], nullable=True), features.to(device)
            ),
            residuals.to(device),
        ),
        interaction_strength(
            as_table(Schema.numeric(features.shape[1], nullable=True), features), residuals
        ).to(device),
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_interaction_strength_dtype(dtype: torch.dtype) -> None:
    features, residuals = _data()
    assert (
        interaction_strength(
            as_table(Schema.numeric(features.shape[1], nullable=True), features),
            residuals.to(dtype),
        ).dtype
        == dtype
    )


def test_interaction_strength_does_not_depend_on_the_mean_of_the_residuals() -> None:
    features, residuals = _data()
    assert objects_are_allclose(
        interaction_strength(
            as_table(Schema.numeric(features.shape[1], nullable=True), features), residuals + 10.0
        ),
        interaction_strength(
            as_table(Schema.numeric(features.shape[1], nullable=True), features), residuals
        ),
        atol=1e-4,
    )


@pytest.mark.parametrize(
    ("features", "residuals"),
    [
        (torch.zeros(4, 2), torch.zeros(4)),
        (torch.zeros(4, 2), torch.zeros(3, 1)),
        (torch.zeros(0, 2), torch.zeros(0, 1)),
    ],
)
def test_interaction_strength_invalid_shapes(
    features: torch.Tensor, residuals: torch.Tensor
) -> None:
    with pytest.raises(ValueError, match=r"Expected data with at least one row"):
        interaction_strength(
            as_table(Schema.numeric(features.shape[1], nullable=True), features), residuals
        )


@pytest.mark.parametrize("value", [float("inf"), float("-inf")])
def test_interaction_strength_non_finite_features(value: float) -> None:
    features = torch.zeros(4, 3)
    features[1, 2] = value
    with pytest.raises(ValueError, match=r"infinite values"):
        interaction_strength(
            as_table(Schema.numeric(features.shape[1], nullable=True), features), torch.zeros(4, 1)
        )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_interaction_strength_non_finite_residuals(value: float) -> None:
    residuals = torch.zeros(4, 1)
    residuals[1, 0] = value
    with pytest.raises(ValueError, match=r"finite residuals"):
        interaction_strength(
            as_table(Schema.numeric(torch.zeros(4, 3).shape[1], nullable=True), torch.zeros(4, 3)),
            residuals,
        )


def test_interaction_strength_invalid_num_bins() -> None:
    x, y = _data()
    with pytest.raises(ValueError, match=r"num_bins"):
        interaction_strength(as_table(Schema.numeric(3), x), y, num_bins=1)


def test_interaction_strength_invalid_pair() -> None:
    x, y = _data()
    with pytest.raises(ValueError, match=r"two different features"):
        interaction_strength(as_table(Schema.numeric(3), x), y, pairs=[(0, 0)])


####################################
#     Tests for _quantile_bins     #
####################################


def test_quantile_bins_values() -> None:
    features = torch.tensor([[4.0, 0.0], [1.0, 0.0], [3.0, 0.0], [2.0, 1.0]])
    assert objects_are_equal(
        _quantile_bins(features, 2), torch.tensor([[1, 0], [0, 0], [1, 0], [0, 1]])
    )


def test_quantile_bins_more_bins_than_samples() -> None:
    assert objects_are_equal(
        _quantile_bins(torch.tensor([[2.0], [1.0]]), 4), torch.tensor([[1], [0]])
    )


@pytest.mark.parametrize("rare", [0.0, 2.0])
def test_quantile_bins_keeps_a_rare_value_in_its_own_bin(rare: float) -> None:
    features = torch.ones(100, 1)
    features[0] = rare
    bins = _quantile_bins(features, 4)
    assert (bins[:, 0] == bins[0, 0]).sum().item() == (features == rare).sum().item()


def test_quantile_bins_constant_feature() -> None:
    assert objects_are_equal(
        _quantile_bins(torch.full((3, 1), 7.0), 2), torch.zeros(3, 1, dtype=torch.long)
    )


def test_quantile_bins_as_many_values_as_bins() -> None:
    features = torch.tensor([[5.0], [-1.0], [5.0], [2.0]])
    assert objects_are_equal(_quantile_bins(features, 3), torch.tensor([[2], [0], [2], [1]]))


####################################
#     Tests for _pair_strength     #
####################################


def test_pair_strength_of_a_checkerboard() -> None:
    # One sample per cell of a 2 x 2 grid, with residuals +1 and -1 on the diagonals.
    residuals = torch.tensor([[1.0], [-1.0], [-1.0], [1.0]], dtype=torch.float64)
    assert (
        _pair_strength(torch.arange(4), residuals, torch.ones(4, dtype=torch.float64), 2).item()
        == 4.0
    )


########################################
#     Tests for the missing values     #
########################################


def test_interaction_strength_with_missing_values_uses_the_observed_rows() -> None:
    x, missing = make_missing_data(32, 2)
    residuals = torch.rand(32, 1, generator=make_generator(1))
    rows = ~missing.any(dim=1)
    assert objects_are_allclose(
        interaction_strength(as_table(Schema.numeric(x.shape[1], nullable=True), x), residuals),
        interaction_strength(
            as_table(Schema.numeric(x[rows].shape[1], nullable=True), x[rows]), residuals[rows]
        ),
    )


def test_interaction_strength_pair_without_observed_row() -> None:
    x = torch.tensor([[torch.nan, 1.0], [2.0, torch.nan]])
    strengths = interaction_strength(
        as_table(Schema.numeric(x.shape[1], nullable=True), x), torch.ones(2, 1)
    )
    assert objects_are_equal(strengths, torch.tensor([0.0]))


def test_interaction_strength_infinite_value_with_missing_values() -> None:
    x = torch.tensor([[torch.inf, 1.0]])
    with pytest.raises(ValueError, match=r"infinite values"):
        interaction_strength(
            as_table(Schema.numeric(x.shape[1], nullable=True), x), torch.ones(1, 1)
        )


def test_quantile_bins_with_missing_values() -> None:
    features = torch.tensor([[2.0], [torch.nan], [1.0]])
    bins = _quantile_bins(features, 4)
    assert objects_are_equal(bins, torch.tensor([[1], [0], [0]]))


def test_quantile_bins_feature_without_observed_value() -> None:
    features = torch.full((2, 1), torch.nan)
    bins = _quantile_bins(features, 4)
    assert objects_are_equal(bins, torch.zeros(2, 1, dtype=torch.long))


##################################
#     Tests for the weights      #
##################################


def test_pair_strength_weight_two_is_the_sample_twice() -> None:
    residuals = torch.tensor([[1.0], [-1.0], [-1.0], [3.0]], dtype=torch.float64)
    weight = torch.tensor([2.0, 1.0, 1.0, 1.0], dtype=torch.float64)
    rows = torch.tensor([0, 1, 2, 3, 0])
    ones = torch.ones(5, dtype=torch.float64)
    assert objects_are_allclose(
        _pair_strength(torch.arange(4), residuals, weight, 2),
        _pair_strength(rows, residuals[rows], ones, 2),
    )


def test_interaction_strength_ignores_the_rows_of_weight_zero() -> None:
    # Two values per feature, so the bins do not depend on the repeated rows.
    features = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]).repeat(2, 1)
    residuals = torch.tensor([1.0, -1.0, -1.0, 1.0, 5.0, 5.0, 5.0, 5.0])[:, None]
    weight = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    data = as_table(Schema.numeric(2), features, weight=weight)
    assert objects_are_allclose(interaction_strength(data, residuals), torch.tensor([4.0]))
