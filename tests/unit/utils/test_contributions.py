from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices
from torch import nn

from tests.helpers import ComputedModel, make_generator, make_missing_data, make_missing_model
from xainam.models import NAM
from xainam.utils.contributions import (
    _sum_contributions,
    compute_contributions_in_batches,
    compute_mean_contributions,
)


class _Identity(ComputedModel):
    r"""A model whose contributions are the features."""

    def __init__(self) -> None:
        super().__init__(2, [(0,), (1,)])

    def _compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input.unsqueeze(-1)


################################################
#     Tests for compute_mean_contributions     #
################################################


def test_compute_mean_contributions() -> None:
    data = torch.tensor([[1.0, 2.0], [3.0, 6.0]])
    assert objects_are_equal(
        compute_mean_contributions(_Identity(), data), torch.tensor([[2.0], [4.0]])
    )


def test_compute_mean_contributions_empty_data() -> None:
    with pytest.raises(ValueError, match=r"number of samples"):
        compute_mean_contributions(_Identity(), torch.zeros(0, 2))


def test_compute_mean_contributions_one_sample() -> None:
    assert objects_are_equal(
        compute_mean_contributions(_Identity(), torch.tensor([[1.0, 2.0]])),
        torch.tensor([[1.0], [2.0]]),
    )


def test_compute_mean_contributions_promotes_to_float32() -> None:
    data = torch.tensor([[1.0, 2.0]], dtype=torch.float16)
    assert compute_mean_contributions(_Identity(), data).dtype == torch.float32


def test_compute_mean_contributions_of_a_float64_model() -> None:
    data = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    assert compute_mean_contributions(_Identity().double(), data).dtype == torch.float64


def test_compute_mean_contributions_uses_the_dtype_of_the_model() -> None:
    data = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    assert compute_mean_contributions(_Identity(), data).dtype == torch.float32


def test_compute_mean_contributions_ignores_dropout() -> None:
    torch.manual_seed(0)
    model = NAM(2, hidden_sizes=(4,), dropout=0.5)
    data = torch.rand(8, 2, generator=make_generator())
    result = compute_mean_contributions(model, data)
    assert objects_are_allclose(result, model.eval()(data).contributions.mean(dim=0).detach())


def test_compute_mean_contributions_does_not_track_the_gradient() -> None:
    result = compute_mean_contributions(NAM(2, hidden_sizes=(4,)), torch.zeros(3, 2))
    assert not result.requires_grad


@pytest.mark.parametrize("training", [True, False])
def test_compute_mean_contributions_restores_the_mode(training: bool) -> None:
    model = _Identity().train(training)
    compute_mean_contributions(model, torch.zeros(3, 2))
    assert model.training is training


@pytest.mark.parametrize("device", get_available_devices())
def test_compute_mean_contributions_device(device: str) -> None:
    result = compute_mean_contributions(_Identity().to(device), torch.zeros(3, 2, device=device))
    assert result.device == torch.zeros(1, device=device).device


@pytest.mark.parametrize("batch_size", [1, 3, 10, 100])
def test_compute_mean_contributions_batch_size(batch_size: int) -> None:
    model = NAM(num_features=3, hidden_sizes=(4,))
    data = torch.rand(10, 3, generator=make_generator())
    assert objects_are_allclose(
        compute_mean_contributions(model, data, batch_size=batch_size),
        compute_mean_contributions(model, data),
    )


def test_compute_mean_contributions_invalid_batch_size() -> None:
    with pytest.raises(ValueError, match=r"batch_size"):
        compute_mean_contributions(NAM(num_features=3), torch.zeros(2, 3), batch_size=0)


####################################################
#     Tests for compute_contributions_in_batches     #
####################################################


@pytest.mark.parametrize("batch_size", [1, 3, 10, 100])
def test_compute_contributions_in_batches(batch_size: int) -> None:
    model = NAM(num_features=3, hidden_sizes=(4,), dropout=0.5).eval()
    data = torch.rand(10, 3, generator=make_generator())
    with torch.no_grad():
        expected = model(data).contributions
    assert objects_are_allclose(
        compute_contributions_in_batches(model, data, batch_size=batch_size), expected
    )


def test_compute_contributions_in_batches_restores_the_mode() -> None:
    model = NAM(num_features=3, dropout=0.5).train()
    compute_contributions_in_batches(model, torch.zeros(4, 3), batch_size=2)
    assert model.training


def test_compute_contributions_in_batches_has_no_gradient() -> None:
    output = compute_contributions_in_batches(NAM(num_features=3), torch.zeros(4, 3))
    assert not output.requires_grad


def test_compute_contributions_in_batches_without_rows() -> None:
    output = compute_contributions_in_batches(NAM(num_features=3), torch.zeros(0, 3))
    assert output.shape == (0, 3, 1)


@pytest.mark.parametrize(("batch_size", "error"), [(0, ValueError), (2.0, TypeError)])
def test_compute_contributions_in_batches_invalid_batch_size(
    batch_size: int, error: type[Exception]
) -> None:
    with pytest.raises(error, match=r"batch_size"):
        compute_contributions_in_batches(
            NAM(num_features=3), torch.zeros(2, 3), batch_size=batch_size
        )


########################################
#     Tests for _sum_contributions     #
########################################


def test_sum_contributions() -> None:
    model = NAM(num_features=3, hidden_sizes=(4,)).eval().half()
    data = torch.rand(5, 3, generator=make_generator()).half()
    with torch.no_grad():
        expected = model(data).contributions.float().sum(dim=0)
        assert objects_are_equal(_sum_contributions(model, data), expected)


def test_compute_contributions_in_batches_not_additive() -> None:
    with pytest.raises(TypeError, match=r"Linear does not have the capability HasTerms"):
        compute_contributions_in_batches(nn.Linear(2, 1), torch.zeros(3, 2))


def test_compute_mean_contributions_not_additive() -> None:
    with pytest.raises(TypeError, match=r"Linear does not have the capability HasTerms"):
        compute_mean_contributions(nn.Linear(2, 1), torch.zeros(3, 2))


#################################################
#     Tests for the masks of missing values     #
#################################################


def test_compute_contributions_in_batches_with_mask() -> None:
    model = make_missing_model()
    x, missing = make_missing_data()
    assert objects_are_allclose(
        compute_contributions_in_batches(model, x, batch_size=3, missing=missing),
        model(x, missing=missing).contributions.detach(),
    )


def test_compute_contributions_in_batches_gives_the_mask_to_the_model() -> None:
    model = NAM(num_features=2, hidden_sizes=(4,))
    x = torch.rand(8, 2, generator=make_generator())
    with pytest.raises(ValueError, match=r"does not handle missing values"):
        compute_contributions_in_batches(
            model, x, batch_size=3, missing=torch.zeros(8, 2, dtype=torch.bool)
        )


def test_compute_contributions_in_batches_mask_not_matching() -> None:
    model = make_missing_model()
    x = torch.rand(8, 2, generator=make_generator())
    with pytest.raises(ValueError, match=r"must be NaN"):
        compute_contributions_in_batches(
            model, x, batch_size=3, missing=torch.ones(8, 2, dtype=torch.bool)
        )


def test_compute_mean_contributions_with_mask() -> None:
    model = make_missing_model()
    x, missing = make_missing_data()
    assert objects_are_allclose(
        compute_mean_contributions(model, x, batch_size=3, missing=missing),
        model(x, missing=missing).contributions.detach().mean(dim=0),
    )


def test_compute_mean_contributions_gives_the_mask_to_the_model() -> None:
    model = NAM(num_features=2, hidden_sizes=(4,))
    x = torch.rand(8, 2, generator=make_generator())
    with pytest.raises(ValueError, match=r"does not handle missing values"):
        compute_mean_contributions(
            model, x, batch_size=3, missing=torch.zeros(8, 2, dtype=torch.bool)
        )


def test_compute_mean_contributions_mask_not_matching() -> None:
    model = make_missing_model()
    x = torch.rand(8, 2, generator=make_generator())
    with pytest.raises(ValueError, match=r"must be NaN"):
        compute_mean_contributions(
            model, x, batch_size=3, missing=torch.ones(8, 2, dtype=torch.bool)
        )


def test_sum_contributions_with_mask() -> None:
    model = make_missing_model()
    x, missing = make_missing_data()
    assert objects_are_allclose(
        _sum_contributions(model, x, missing=missing),
        model(x, missing=missing).contributions.detach().sum(dim=0),
    )


def test_compute_mean_contributions_nan_without_mask() -> None:
    x, _ = make_missing_data()
    with pytest.raises(ValueError, match=r"NaN values but no mask"):
        compute_mean_contributions(make_missing_model(), x)
