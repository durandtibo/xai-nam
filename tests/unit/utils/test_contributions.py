from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import make_generator
from xainam.models import NAM, BaseAdditiveModel
from xainam.utils.contributions import compute_mean_contributions


class _Identity(BaseAdditiveModel):
    r"""A model whose contributions are the features."""

    def __init__(self) -> None:
        super().__init__(2, [(0,), (1,)])

    def compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input.unsqueeze(-1)


################################################
#     Tests for compute_mean_contributions     #
################################################


def test_compute_mean_contributions() -> None:
    data = torch.tensor([[1.0, 2.0], [3.0, 6.0]])
    assert objects_are_equal(
        compute_mean_contributions(_Identity(), data), torch.tensor([[2.0], [4.0]])
    )


def test_compute_mean_contributions_one_sample() -> None:
    assert objects_are_equal(
        compute_mean_contributions(_Identity(), torch.tensor([[1.0, 2.0]])),
        torch.tensor([[1.0], [2.0]]),
    )


def test_compute_mean_contributions_promotes_to_float32() -> None:
    data = torch.tensor([[1.0, 2.0]], dtype=torch.float16)
    assert compute_mean_contributions(_Identity(), data).dtype == torch.float32


def test_compute_mean_contributions_keeps_float64() -> None:
    data = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    assert compute_mean_contributions(_Identity(), data).dtype == torch.float64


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
