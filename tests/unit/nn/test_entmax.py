from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import make_generator
from xainam.nn import entmax15, entmoid15


def _scores() -> torch.Tensor:
    return torch.randn(20, 6, generator=make_generator(), dtype=torch.double) * 2


###############################
#     Tests for entmax15      #
###############################


def test_entmax15_sums_to_one() -> None:
    assert objects_are_allclose(entmax15(_scores()).sum(dim=-1), torch.ones(20, dtype=torch.double))


def test_entmax15_satisfies_the_optimality_conditions() -> None:
    scores = _scores()
    probabilities = entmax15(scores)
    # At the optimum, x / 2 - sqrt(p) is constant on the support and x / 2 is lower outside it.
    threshold = scores / 2 - probabilities.sqrt()
    support = probabilities > 0
    highest = torch.where(support, threshold, -torch.inf).amax(dim=-1, keepdim=True)
    lowest = torch.where(support, threshold, torch.inf).amin(dim=-1, keepdim=True)
    assert objects_are_allclose(highest, lowest)
    assert bool(((scores / 2 <= highest + 1e-9) | support).all())


def test_entmax15_is_sparse() -> None:
    assert objects_are_equal(entmax15(torch.tensor([5.0, 0.0, 0.0])), torch.tensor([1.0, 0, 0]))


@pytest.mark.parametrize("dim", [0, 1, -1])
def test_entmax15_dim(dim: int) -> None:
    probabilities = entmax15(_scores(), dim=dim)
    assert objects_are_allclose(probabilities.sum(dim=dim), torch.ones_like(_scores().sum(dim=dim)))


def test_entmax15_gradient() -> None:
    assert torch.autograd.gradcheck(entmax15, (_scores().requires_grad_(),))


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_entmax15_propagates_non_finite_scores(value: float) -> None:
    assert entmax15(torch.tensor([value, 1.0])).isnan().any()


def test_entmax15_nan_does_not_change_the_other_rows() -> None:
    probabilities = entmax15(torch.tensor([[float("nan"), 1.0], [1.0, 1.0]]))
    assert objects_are_allclose(probabilities[1], torch.tensor([0.5, 0.5]))


def test_entmax15_gives_no_probability_to_minus_infinity() -> None:
    assert objects_are_equal(entmax15(torch.tensor([-float("inf"), 1.0])), torch.tensor([0.0, 1.0]))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_entmax15_dtype(dtype: torch.dtype) -> None:
    assert entmax15(torch.zeros(2, 3, dtype=dtype)).dtype == dtype


@pytest.mark.parametrize("device", get_available_devices())
def test_entmax15_device(device: str) -> None:
    assert entmax15(torch.zeros(3, device=device)).device == torch.device(device)


################################
#     Tests for entmoid15      #
################################


def test_entmoid15_equals_entmax15_of_two_scores() -> None:
    x = torch.linspace(-4.0, 4.0, 81, dtype=torch.double)
    pairs = torch.stack([x, torch.zeros_like(x)], dim=-1)
    assert objects_are_allclose(entmoid15(x), entmax15(pairs)[:, 0], atol=1e-6)


def test_entmoid15_is_exactly_flat_far_from_zero() -> None:
    assert objects_are_equal(entmoid15(torch.tensor([-10.0, 10.0])), torch.tensor([0.0, 1.0]))


def test_entmoid15_gradient() -> None:
    x = torch.tensor([-3.0, -1.0, 0.5, 1.9, 2.5], dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(entmoid15, (x,))


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_entmoid15_dtype(dtype: torch.dtype) -> None:
    assert entmoid15(torch.zeros(3, dtype=dtype)).dtype == dtype
