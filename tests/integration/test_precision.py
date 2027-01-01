from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from tests.helpers import as_table, make_generator
from xainam.data import Schema
from xainam.explain import LaplaceApproximation, purify
from xainam.interactions import interaction_strength
from xainam.metrics import auroc, rmse
from xainam.models import GPNAM, NAM
from xainam.tasks import Regression
from xainam.training import fit_ridge

########################################
#     Tests for float32 accuracy     #
########################################


def test_auroc_float32_is_close_to_float64() -> None:
    generator = make_generator()
    scores = torch.randn(1_000_000, generator=generator, dtype=torch.float64)
    labels = (torch.rand(1_000_000, generator=generator) < 0.5).long()
    assert auroc(scores.float(), labels).item() == pytest.approx(
        auroc(scores, labels).item(), abs=1e-6
    )


def test_rmse_of_float16_does_not_overflow() -> None:
    result = rmse(torch.full((4,), 300.0, dtype=torch.float16), torch.zeros(4, dtype=torch.float16))
    assert result.item() == 300.0


def test_interaction_strength_of_residuals_with_a_large_mean() -> None:
    generator = make_generator()
    features = torch.rand(200_000, 3, generator=generator)
    residuals = 10.0 + torch.randn(200_000, 1, generator=generator)
    assert objects_are_allclose(
        interaction_strength(
            as_table(Schema.numeric(features.shape[1], nullable=True), features), residuals
        ),
        interaction_strength(
            as_table(Schema.numeric(features.shape[1], nullable=True), features), residuals.double()
        ).float(),
        rtol=1e-2,
        atol=0.1,
    )


@pytest.mark.parametrize("regularization", [1e-2, 1e-4, 1e-6])
def test_fit_ridge_float32_is_as_accurate_as_float64(regularization: float) -> None:
    generator = make_generator()
    x = torch.rand(2000, 3, generator=generator, dtype=torch.float64) * 2 - 1
    target = torch.sin(3 * x).sum(dim=1, keepdim=True)
    torch.manual_seed(0)
    model = GPNAM(Schema.numeric(3), Regression(), num_frequencies=30).double()
    reference = GPNAM(Schema.numeric(3), Regression(), num_frequencies=30).double()
    reference.load_state_dict(model.state_dict())
    fit_ridge(reference, as_table(reference, x, target), regularization=regularization)
    fit_ridge(
        model.float(),
        as_table(model.float(), x.float(), target.float()),
        regularization=regularization,
    )
    error = rmse(model(x.float()).outputs.detach().double(), target)
    best = rmse(reference(x).outputs.detach(), target)
    assert error.item() <= 1.1 * best.item() + 1e-3


@pytest.mark.parametrize("prior_precision", [10.0, 1.0])
def test_laplace_float32_is_close_to_float64(prior_precision: float) -> None:
    generator = make_generator()
    x = torch.rand(5000, 2, generator=generator) * 2 - 1
    target = x.sum(dim=1, keepdim=True)
    torch.manual_seed(0)
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(8,))
    low = LaplaceApproximation(model, prior_precision=prior_precision)
    low.fit(as_table(low.model, x, target))
    variance = low.variance(as_table(low.model, x))
    model.double()
    high = LaplaceApproximation(model, prior_precision=prior_precision)
    high.fit(as_table(high.model, x.double(), target.double()))
    assert objects_are_allclose(
        variance.double(), high.variance(as_table(high.model, x.double())), rtol=1e-2, atol=1e-8
    )


def test_purify_cannot_reach_a_tiny_tolerance_in_float32() -> None:
    x = torch.rand(100_000, 2, generator=make_generator())
    torch.manual_seed(0)
    model = NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(8,)).eval()
    with pytest.raises(RuntimeError, match=r"not purified"):
        purify(model, as_table(model, x), tolerance=1e-10)


def test_purify_float32_is_close_to_float64() -> None:
    x = torch.rand(100_000, 2, generator=make_generator())
    torch.manual_seed(0)
    model = NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(8,)).eval()
    low = purify(model, as_table(model, x))(x).contributions.detach()
    high = purify(model.double(), as_table(model.double(), x.double()))(
        x.double()
    ).contributions.detach()
    assert objects_are_allclose(low.double(), high, atol=1e-4)
