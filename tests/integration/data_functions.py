r"""Contain the public functions that read data, for the tests of the
data and of the devices."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from tests.helpers import as_table, categorical_schema, make_codes, make_generator
from xainam.data import MinMaxScaler, Schema, TableData, sample_risk_sets
from xainam.explain import (
    LaplaceApproximation,
    feature_importance,
    group_importance,
    local_contributions,
    pattern_gam,
    purify,
    shape_curves,
    shape_surfaces,
)
from xainam.interactions import interaction_strength
from xainam.models import ANOVATPNN, GPNAM, NAM, NATT, NODEGAM, BayesNAM, DNAMite, SplineNAM
from xainam.plot import plot_shape_curves
from xainam.tasks import Regression
from xainam.training import fit, fit_ridge, prune_terms, train_gaminet

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


def make_data() -> torch.Tensor:
    return torch.rand(8, 2, generator=make_generator())


def make_target() -> torch.Tensor:
    return torch.zeros(8, 1)


def make_model(device: str, *, pairs: str | Sequence[tuple[int, int]] = ()) -> NAM:
    return NAM(Schema.numeric(2), Regression(), pairs=pairs, hidden_sizes=(4,)).to(device)


def _natt(device: str) -> NATT:
    return NATT(categorical_schema(2, {1: 2}), Regression(), embedding_dim=4).to(device)


def fit_nothing(*args: object) -> None:
    pass


def _table(x: torch.Tensor, target: torch.Tensor | None = None) -> TableData:
    return as_table(Schema.numeric(x.shape[1]), x, target)


def _laplace(x: torch.Tensor, device: str) -> None:
    LaplaceApproximation(make_model(device)).fit(_table(x, make_target()))


def _laplace_variance(x: torch.Tensor, device: str) -> None:
    laplace = LaplaceApproximation(make_model(device))
    laplace.fit(_table(make_data(), make_target()))
    laplace.variance(_table(x))


# Each function receives the features, which the test can make bad, and the device of its model.
# The other data are on the CPU.
FUNCTIONS: dict[str, Callable[[torch.Tensor, str], object]] = {
    "fit": lambda x, device: fit(make_model(device), _table(x, make_target()), max_epochs=1),
    "fit-validation": lambda x, device: fit(
        make_model(device),
        _table(make_data(), make_target()),
        val=_table(x, make_target()),
        max_epochs=1,
    ),
    "prune_terms": lambda x, device: prune_terms(
        make_model(device), _table(x), _table(make_data(), make_target())
    ),
    "prune_terms-validation": lambda x, device: prune_terms(
        make_model(device), _table(make_data()), _table(x, make_target())
    ),
    "train_gaminet": lambda x, device: train_gaminet(
        lambda pairs: make_model(device, pairs=pairs),
        _table(x, make_target()),
        _table(make_data(), make_target()),
        fit=fit_nothing,
    ),
    "initialize": lambda x, device: make_model(device).initialize(_table(x)),
    "initialize-SplineNAM": lambda x, device: (
        SplineNAM(Schema.numeric(2), Regression()).to(device).initialize(_table(x))
    ),
    "initialize-DNAMite": lambda x, device: (
        DNAMite(Schema.numeric(2), Regression(), num_bins=4).to(device).initialize(_table(x))
    ),
    "initialize-ANOVATPNN": lambda x, device: (
        ANOVATPNN(Schema.numeric(2), Regression()).to(device).initialize(_table(x))
    ),
    "initialize-NODEGAM": lambda x, device: (
        NODEGAM(Schema.numeric(2), Regression(), num_layers=1, num_trees=4, depth=2)
        .to(device)
        .initialize(_table(x))
    ),
    "sample_risk_sets": lambda x, _: sample_risk_sets(x, torch.ones(len(x)), torch.ones(len(x))),
    "switch_off": lambda x, device: make_model(device).switch_off([0], _table(x)),
    "fit_ridge": lambda x, device: fit_ridge(
        GPNAM(Schema.numeric(2), Regression(), num_frequencies=4).to(device),
        _table(x, make_target()),
    ),
    "sample_contributions": lambda x, device: (
        BayesNAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
        .to(device)
        .sample_contributions(x, 1)
    ),
    "compute_attention": lambda x, device: _natt(device).compute_attention(x),
    "categorical_importance": lambda x, device: _natt(device).categorical_importance(
        as_table(categorical_schema(2, {1: 2}), make_codes(_natt("cpu"), x))
    ),
    "laplace-fit": _laplace,
    "laplace-variance": _laplace_variance,
    "pattern_gam": lambda x, device: pattern_gam(make_model(device), _table(x, make_target())),
    "feature_importance": lambda x, device: feature_importance(make_model(device), _table(x)),
    "group_importance": lambda x, device: group_importance(
        make_model(device), _table(x), groups=[[0]]
    ),
    "local_contributions-input": lambda x, device: local_contributions(
        make_model(device), _table(x), _table(make_data())
    ),
    "local_contributions-data": lambda x, device: local_contributions(
        make_model(device), _table(make_data()), _table(x)
    ),
    "shape_curves": lambda x, device: shape_curves(make_model(device), _table(x)),
    "shape_surfaces": lambda x, device: shape_surfaces(make_model(device, pairs="all"), _table(x)),
    "plot_shape_curves": lambda x, device: plot_shape_curves(make_model(device), _table(x)),
    "purify": lambda x, device: purify(make_model(device, pairs="all"), _table(x)),
    "compute_contributions": lambda x, device: make_model(device).compute_contributions(_table(x)),
    "predict": lambda x, device: make_model(device).predict(_table(x)),
    "compute_mean_contributions": lambda x, device: make_model(device).compute_mean_contributions(
        _table(x)
    ),
    "interaction_strength": lambda x, _: interaction_strength(
        as_table(Schema.numeric(x.shape[1], nullable=True), x), make_target()
    ),
    "MinMaxScaler.fit": lambda x, _: MinMaxScaler(2).fit(x),
    "TableData": lambda x, _: _table(x, make_target()),
}
