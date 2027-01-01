from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from torch import nn

from tests.helpers import make_generator
from xainam.utils.batching import _sum_rows, evaluate_batches, mean_batches


class _Recorder(nn.Module):
    r"""Record the size of each batch and whether it was in training mode."""

    def __init__(self) -> None:
        super().__init__()
        self.sizes: list[int] = []
        self.modes: list[bool] = []
        self.weight = nn.Parameter(torch.tensor(2.0))

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        self.sizes.append(len(input))
        self.modes.append(self.training)
        return input * self.weight


def _data() -> torch.Tensor:
    return torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])


######################################
#     Tests for evaluate_batches     #
######################################


@pytest.mark.parametrize("batch_size", [1, 2, 5, 10])
def test_evaluate_batches(batch_size: int) -> None:
    module = _Recorder()
    output = evaluate_batches(module, _data(), module, batch_size=batch_size)
    assert objects_are_equal(output, torch.tensor([[2.0], [4.0], [6.0], [8.0], [10.0]]))


def test_evaluate_batches_evaluates_a_batch_at_a_time() -> None:
    module = _Recorder()
    evaluate_batches(module, _data(), module, batch_size=2)
    assert module.sizes == [2, 2, 1]


def test_evaluate_batches_uses_the_evaluation_mode() -> None:
    module = _Recorder().train()
    evaluate_batches(module, _data(), module)
    assert module.modes == [False]


@pytest.mark.parametrize("training", [True, False])
def test_evaluate_batches_restores_the_mode(training: bool) -> None:
    module = _Recorder().train(training)
    evaluate_batches(module, _data(), module)
    assert module.training is training


def test_evaluate_batches_has_no_gradient() -> None:
    module = _Recorder()
    assert not evaluate_batches(module, _data(), module).requires_grad


def test_evaluate_batches_without_row() -> None:
    module = _Recorder()
    assert evaluate_batches(module, torch.zeros(0, 1), module).shape == (0, 1)


@pytest.mark.parametrize(("batch_size", "error"), [(0, ValueError), (1.5, TypeError)])
def test_evaluate_batches_invalid_batch_size(batch_size: int, error: type[Exception]) -> None:
    module = _Recorder()
    with pytest.raises(error, match=r"batch_size"):
        evaluate_batches(module, _data(), module, batch_size=batch_size)


##################################
#     Tests for mean_batches     #
##################################


@pytest.mark.parametrize("batch_size", [1, 2, 5, 10])
def test_mean_batches(batch_size: int) -> None:
    module = _Recorder()
    output = mean_batches(module, _data(), module, batch_size=batch_size)
    assert objects_are_allclose(output, torch.tensor([6.0]))


def test_mean_batches_does_not_change_the_data() -> None:
    data = torch.rand(6, 2, generator=make_generator())
    expected = data.clone()
    mean_batches(nn.Identity(), data, lambda batch: batch, batch_size=2)
    assert objects_are_equal(data, expected)


def test_mean_batches_promotes_to_float32() -> None:
    data = torch.ones(2, 1, dtype=torch.float16)
    assert mean_batches(nn.Identity(), data, lambda batch: batch).dtype == torch.float32


@pytest.mark.parametrize("training", [True, False])
def test_mean_batches_restores_the_mode(training: bool) -> None:
    module = _Recorder().train(training)
    mean_batches(module, _data(), module)
    assert module.training is training


def test_mean_batches_invalid_batch_size() -> None:
    with pytest.raises(ValueError, match=r"batch_size"):
        mean_batches(nn.Identity(), _data(), lambda batch: batch, batch_size=0)


###############################
#     Tests for _sum_rows     #
###############################


def test_sum_rows() -> None:
    values = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    assert objects_are_equal(_sum_rows(values), torch.tensor([4.0, 6.0]))


def test_sum_rows_promotes_to_float32() -> None:
    assert _sum_rows(torch.ones(2, 1, dtype=torch.float16)).dtype == torch.float32


def test_sum_rows_keeps_float64() -> None:
    assert _sum_rows(torch.ones(2, 1, dtype=torch.float64)).dtype == torch.float64
