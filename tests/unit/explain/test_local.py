from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from tests.helpers import ComputedModel, make_generator, make_missing_data, make_missing_model
from xainam.data import Schema
from xainam.explain import LocalExplanation, local_contributions
from xainam.models import NAM, Ensemble
from xainam.tasks import Regression


class _Identity(ComputedModel):
    r"""A model whose contributions are the features."""

    def __init__(self) -> None:
        super().__init__(2, [(0,), (1,)])

    def _compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input.unsqueeze(-1)


DATA = torch.tensor([[1.0, 2.0], [3.0, 6.0]])


#########################################
#     Tests for local_contributions     #
#########################################


def test_local_contributions() -> None:
    output = local_contributions(_Identity(), torch.tensor([[5.0, 1.0]]), DATA)
    assert objects_are_equal(
        output,
        LocalExplanation(
            baseline=torch.tensor([6.0]),
            contributions=torch.tensor([[[3.0], [-3.0]]]),
            prediction=torch.tensor([[6.0]]),
        ),
    )


def test_local_contributions_add_up_to_the_prediction() -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(2), task=Regression(3), hidden_sizes=(4,))
    data = torch.rand(8, 2, generator=make_generator())
    output = local_contributions(model, data[:2], data)
    assert output.baseline.shape == (3,)
    assert objects_are_allclose(
        output.prediction, output.baseline + output.contributions.sum(dim=1), atol=1e-6
    )


def test_local_contributions_empty_input() -> None:
    output = local_contributions(_Identity(), torch.zeros(0, 2), DATA)
    assert output.contributions.shape == (0, 2, 1)


def test_local_contributions_ensemble() -> None:
    torch.manual_seed(0)
    ensemble = Ensemble([NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)) for _ in range(2)])
    data = torch.rand(8, 2, generator=make_generator())
    output = local_contributions(ensemble, data, data)
    assert objects_are_allclose(output.contributions.mean(dim=0), torch.zeros(2, 1), atol=1e-6)


def test_local_contributions_does_not_modify_the_model() -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,), dropout=0.5)
    state = {key: value.clone() for key, value in model.state_dict().items()}
    local_contributions(model, DATA, DATA)
    assert objects_are_equal(dict(model.state_dict()), state)
    assert model.training


def test_local_contributions_follows_further_training() -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    data = torch.rand(8, 2, generator=make_generator())
    local_contributions(model, data, data)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.5)
    mean = local_contributions(model, data, data).contributions.mean(dim=0)
    assert objects_are_allclose(mean, torch.zeros_like(mean), atol=1e-6)


def test_local_contributions_wrong_input_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected an input of shape"):
        local_contributions(_Identity(), torch.zeros(2, 3), DATA)


def test_local_contributions_without_data() -> None:
    with pytest.raises(ValueError, match=r"Expected features of shape"):
        local_contributions(_Identity(), DATA, torch.zeros(0, 2))


#################################################
#     Tests for the masks of missing values     #
#################################################


def test_local_contributions_with_masks() -> None:
    model = make_missing_model()
    x, missing = make_missing_data()
    contributions = model(x, missing=missing).contributions.detach()
    assert objects_are_allclose(
        local_contributions(model, x, x, missing=missing, features_missing=missing).contributions,
        contributions - contributions.mean(dim=0),
    )


@pytest.mark.parametrize("name", ["missing", "features_missing"])
def test_local_contributions_gives_the_mask_to_the_model(name: str) -> None:
    model = NAM(schema=Schema.numeric(2), task=Regression(), hidden_sizes=(4,))
    x = torch.rand(8, 2, generator=make_generator())
    kwargs: dict[str, Any] = {name: torch.zeros(8, 2, dtype=torch.bool)}
    with pytest.raises(ValueError, match=r"does not handle missing values"):
        local_contributions(model, x, x, **kwargs)


@pytest.mark.parametrize("name", ["missing", "features_missing"])
def test_local_contributions_mask_not_matching(name: str) -> None:
    model = make_missing_model()
    x = torch.rand(8, 2, generator=make_generator())
    kwargs: dict[str, Any] = {name: torch.ones(8, 2, dtype=torch.bool)}
    with pytest.raises(ValueError, match=r"must be NaN"):
        local_contributions(model, x, x, **kwargs)


def test_local_contributions_nan_without_mask() -> None:
    x, _ = make_missing_data()
    with pytest.raises(ValueError, match=r"NaN values but no mask"):
        local_contributions(make_missing_model(), x, x)
