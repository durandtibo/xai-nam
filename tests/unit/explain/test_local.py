from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from tests.helpers import (
    ComputedModel,
    as_table,
    make_generator,
    make_missing_data,
    make_missing_model,
)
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
    output = local_contributions(
        _Identity(), as_table(_Identity(), torch.tensor([[5.0, 1.0]])), as_table(_Identity(), DATA)
    )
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
    output = local_contributions(model, as_table(model, data[:2]), as_table(model, data))
    assert output.baseline.shape == (3,)
    assert objects_are_allclose(
        output.prediction, output.baseline + output.contributions.sum(dim=1), atol=1e-6
    )


def test_local_contributions_empty_input() -> None:
    output = local_contributions(
        _Identity(), as_table(_Identity(), torch.zeros(0, 2)), as_table(_Identity(), DATA)
    )
    assert output.contributions.shape == (0, 2, 1)


def test_local_contributions_ensemble() -> None:
    torch.manual_seed(0)
    ensemble = Ensemble([NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)) for _ in range(2)])
    data = torch.rand(8, 2, generator=make_generator())
    output = local_contributions(ensemble, as_table(ensemble, data), as_table(ensemble, data))
    assert objects_are_allclose(output.contributions.mean(dim=0), torch.zeros(2, 1), atol=1e-6)


def test_local_contributions_does_not_modify_the_model() -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,), dropout=0.5)
    state = {key: value.clone() for key, value in model.state_dict().items()}
    local_contributions(model, as_table(model, DATA), as_table(model, DATA))
    assert objects_are_equal(dict(model.state_dict()), state)
    assert model.training


def test_local_contributions_follows_further_training() -> None:
    torch.manual_seed(0)
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    data = torch.rand(8, 2, generator=make_generator())
    local_contributions(model, as_table(model, data), as_table(model, data))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.5)
    mean = local_contributions(
        model, as_table(model, data), as_table(model, data)
    ).contributions.mean(dim=0)
    assert objects_are_allclose(mean, torch.zeros_like(mean), atol=1e-6)


def test_local_contributions_wrong_input_shape() -> None:
    with pytest.raises(ValueError, match=r"number of features"):
        local_contributions(
            _Identity(), as_table(_Identity(), torch.zeros(2, 3)), as_table(_Identity(), DATA)
        )


def test_local_contributions_without_data() -> None:
    with pytest.raises(ValueError, match=r"Expected features of shape"):
        local_contributions(
            _Identity(), as_table(_Identity(), DATA), as_table(_Identity(), torch.zeros(0, 2))
        )


########################################
#     Tests for the missing values     #
########################################


def test_local_contributions_with_missing_values() -> None:
    model = make_missing_model()
    x, _ = make_missing_data()
    contributions = model(x).contributions.detach()
    assert objects_are_allclose(
        local_contributions(model, as_table(model, x), as_table(model, x)).contributions,
        contributions - contributions.mean(dim=0),
    )


def test_local_contributions_nan_not_nullable() -> None:
    x, _ = make_missing_data()
    with pytest.raises(ValueError, match=r"is not nullable"):
        local_contributions(
            NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)),
            as_table(NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)), x),
            as_table(NAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)), x),
        )
