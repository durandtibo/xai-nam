r"""Test that the functions that read data reject the values that they
cannot use."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from tests.helpers import make_generator
from xainam.data import (
    MinMaxScaler,
    MissingIndicatorImputer,
    TabularData,
    sample_risk_sets,
)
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
from xainam.losses import (
    BCEWithLogitsLoss,
    CoxLoss,
    CoxTimeLoss,
    EvidentialClassificationLoss,
    EvidentialRegressionLoss,
    InverseGammaNLLLoss,
    IPCWBrierLoss,
    MSELoss,
    NormalNLLLoss,
)
from xainam.models import GPNAM, NAM, NATT, BayesNAM
from xainam.plot import plot_shape_curves
from xainam.training import fit, prune_terms, train_gaminet
from xainam.utils.contributions import compute_contributions_in_batches, compute_mean_contributions

if TYPE_CHECKING:
    from collections.abc import Callable

    from xainam.losses import BaseLoss

NAN = float("nan")
INF = float("inf")


def _data() -> torch.Tensor:
    return torch.rand(8, 2, generator=make_generator())


def _target() -> torch.Tensor:
    return torch.zeros(8, 1)


def _model() -> NAM:
    return NAM(2, hidden_sizes=(4,))


def _fit_nothing(*args: object) -> None:
    pass


def _laplace(x: torch.Tensor) -> None:
    LaplaceApproximation(_model()).fit(x, _target())


def _laplace_variance(x: torch.Tensor) -> None:
    laplace = LaplaceApproximation(_model())
    laplace.fit(_data(), _target())
    laplace.variance(x)


# Each function receives bad features and valid other arguments.
FUNCTIONS: dict[str, Callable[[torch.Tensor], object]] = {
    "fit": lambda x: fit(_model(), x, _target(), loss=MSELoss(), max_epochs=1),
    "fit-validation": lambda x: fit(
        _model(),
        _data(),
        _target(),
        loss=MSELoss(),
        val_features=x,
        val_target=_target(),
        max_epochs=1,
    ),
    "prune_terms": lambda x: prune_terms(_model(), x, _data(), _target(), loss=MSELoss()),
    "prune_terms-validation": lambda x: prune_terms(
        _model(), _data(), x, _target(), loss=MSELoss()
    ),
    "train_gaminet": lambda x: train_gaminet(
        lambda pairs: NAM(2, pairs=pairs, hidden_sizes=(4,)),
        x,
        _target(),
        _data(),
        _target(),
        fit=_fit_nothing,
        loss=MSELoss(),
    ),
    "initialize": lambda x: _model().initialize(x),
    "switch_off": lambda x: _model().switch_off([0], x),
    "fit_ridge": lambda x: GPNAM(2, num_frequencies=4).fit_ridge(x, _target()),
    "sample_contributions": lambda x: BayesNAM(2, hidden_sizes=(4,)).sample_contributions(x, 1),
    "compute_attention": lambda x: NATT(
        2, categorical_features={1: 2}, embedding_dim=4
    ).compute_attention(x),
    "categorical_importance": lambda x: NATT(
        2, categorical_features={1: 2}, embedding_dim=4
    ).categorical_importance(x),
    "laplace-fit": _laplace,
    "laplace-variance": _laplace_variance,
    "pattern_gam": lambda x: pattern_gam(_model(), x, _target()),
    "feature_importance": lambda x: feature_importance(_model(), x),
    "group_importance": lambda x: group_importance(_model(), x, groups=[[0]]),
    "local_contributions-input": lambda x: local_contributions(_model(), x, _data()),
    "local_contributions-data": lambda x: local_contributions(_model(), _data(), x),
    "shape_curves": lambda x: shape_curves(_model(), x),
    "shape_surfaces": lambda x: shape_surfaces(NAM(2, pairs="all", hidden_sizes=(4,)), x),
    "plot_shape_curves": lambda x: plot_shape_curves(_model(), x),
    "purify": lambda x: purify(NAM(2, pairs="all", hidden_sizes=(4,)), x),
    "compute_contributions": lambda x: compute_contributions_in_batches(_model(), x),
    "compute_mean_contributions": lambda x: compute_mean_contributions(_model(), x),
    "interaction_strength": lambda x: interaction_strength(x, _target()),
    "MinMaxScaler.fit": lambda x: MinMaxScaler(2).fit(x),
    "MissingIndicatorImputer.fit": lambda x: MissingIndicatorImputer(2).fit(x),
    "TabularData": lambda x: TabularData(
        features=x, targets=_target(), feature_names=("a", "b"), target_names=("y",)
    ),
}


##############################
#     Tests for features     #
##############################


@pytest.mark.parametrize("function", FUNCTIONS.values(), ids=FUNCTIONS.keys())
def test_unmarked_nan_feature(function: Callable[[torch.Tensor], object]) -> None:
    x = _data()
    x[1, 0] = NAN
    with pytest.raises(ValueError, match=r"NaN values"):
        function(x)


@pytest.mark.parametrize("function", FUNCTIONS.values(), ids=FUNCTIONS.keys())
def test_infinite_feature(function: Callable[[torch.Tensor], object]) -> None:
    x = _data()
    x[1, 0] = INF
    with pytest.raises(ValueError, match=r"infinite values"):
        function(x)


def test_sample_risk_sets_infinite_feature() -> None:
    x = _data()
    x[1, 0] = INF
    with pytest.raises(ValueError, match=r"infinite values"):
        sample_risk_sets(x, torch.ones(8), torch.ones(8))


#############################
#     Tests for targets     #
#############################


LOSSES: dict[str, tuple[BaseLoss, torch.Tensor]] = {
    "MSELoss": (MSELoss(), torch.tensor([[NAN]])),
    "BCEWithLogitsLoss": (BCEWithLogitsLoss(), torch.tensor([[3.0]])),
    "NormalNLLLoss": (NormalNLLLoss(), torch.tensor([[INF]])),
    "InverseGammaNLLLoss": (InverseGammaNLLLoss(), torch.tensor([[0.0]])),
    "EvidentialRegressionLoss": (EvidentialRegressionLoss(), torch.tensor([[NAN]])),
    "EvidentialClassificationLoss": (EvidentialClassificationLoss(), torch.tensor([[2.0, -1.0]])),
    "CoxLoss": (CoxLoss(), torch.tensor([[1.0, 2.0]])),
    "CoxTimeLoss": (CoxTimeLoss(), torch.tensor([[0, 2]])),
    "IPCWBrierLoss": (
        IPCWBrierLoss(torch.tensor([1.0, 2.0]), torch.tensor([1, 1])),
        torch.tensor([[1.0, 0.5]]),
    ),
}


@pytest.mark.parametrize(("loss", "target"), LOSSES.values(), ids=LOSSES.keys())
def test_target_out_of_domain(loss: BaseLoss, target: torch.Tensor) -> None:
    with pytest.raises(ValueError, match=r"Expected"):
        loss.validate_target(target)


@pytest.mark.parametrize(
    "function",
    [
        lambda y: fit(_model(), _data(), y, loss=MSELoss(), max_epochs=1),
        lambda y: fit(
            _model(),
            _data(),
            _target(),
            loss=MSELoss(),
            val_features=_data(),
            val_target=y,
            max_epochs=1,
        ),
        lambda y: prune_terms(_model(), _data(), _data(), y, loss=MSELoss()),
        lambda y: train_gaminet(
            lambda pairs: NAM(2, pairs=pairs, hidden_sizes=(4,)),
            _data(),
            y,
            _data(),
            _target(),
            fit=_fit_nothing,
            loss=MSELoss(),
        ),
        lambda y: GPNAM(2, num_frequencies=4).fit_ridge(_data(), y),
        lambda y: LaplaceApproximation(_model()).fit(_data(), y),
        lambda y: pattern_gam(_model(), _data(), y),
    ],
    ids=[
        "fit",
        "fit-validation",
        "prune_terms",
        "train_gaminet",
        "fit_ridge",
        "laplace",
        "pattern",
    ],
)
def test_nan_target(function: Callable[[torch.Tensor], object]) -> None:
    target = _target()
    target[1] = NAN
    with pytest.raises(ValueError, match=r"finite targets"):
        function(target)
