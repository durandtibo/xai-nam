from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose
from coola.utils.tensor import get_available_devices

from tests.helpers import make_generator
from xainam.metrics import auroc

###########################
#     Tests for auroc     #
###########################


@pytest.mark.parametrize(
    ("scores", "labels", "expected"),
    [
        ([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1], 0.75),
        ([1.0, 2.0, 3.0, 4.0], [0, 0, 1, 1], 1.0),
        ([4.0, 3.0, 2.0, 1.0], [0, 0, 1, 1], 0.0),
        ([1.0, 1.0, 1.0, 1.0], [0, 1, 0, 1], 0.5),
        ([1.0, 2.0, 2.0, 3.0], [0, 0, 1, 1], 0.875),
    ],
)
def test_auroc(scores: list[float], labels: list[int], expected: float) -> None:
    assert objects_are_allclose(
        auroc(torch.tensor(scores), torch.tensor(labels)),
        torch.tensor(expected),
    )


def test_auroc_column_vectors() -> None:
    assert objects_are_allclose(
        auroc(torch.tensor([[0.0], [1.0]]), torch.tensor([[0.0], [1.0]])),
        torch.tensor(1.0),
    )


@pytest.mark.parametrize("device", get_available_devices())
def test_auroc_device(device: str) -> None:
    result = auroc(
        torch.tensor([0.1, 0.4, 0.35, 0.8], device=device),
        torch.tensor([0, 0, 1, 1], device=device),
    )
    assert objects_are_allclose(result, torch.tensor(0.75, device=device))


def test_auroc_equals_pairwise_definition() -> None:
    generator = make_generator()
    scores = torch.randint(0, 5, (30,), generator=generator).float()
    labels = torch.randint(0, 2, (30,), generator=generator)
    difference = scores[labels == 1][:, None] - scores[labels == 0][None, :]
    expected = ((difference > 0).float() + 0.5 * (difference == 0).float()).mean()
    assert objects_are_allclose(auroc(scores, labels), expected)


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [
        (torch.float16, torch.float32),
        (torch.float32, torch.float32),
        (torch.float64, torch.float64),
        (torch.long, torch.float32),
    ],
)
def test_auroc_dtype(dtype: torch.dtype, expected: torch.dtype) -> None:
    scores = torch.tensor([1, 2, 3, 4], dtype=dtype)
    assert auroc(scores, torch.tensor([0, 0, 1, 1])).dtype == expected


@pytest.mark.parametrize(("first", "second"), [((3,), (3, 1)), ((3, 2), (3, 2))])
def test_auroc_invalid_shapes(first: tuple[int, ...], second: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"same shape"):
        auroc(torch.zeros(first), torch.zeros(second))


def test_auroc_invalid_label() -> None:
    with pytest.raises(ValueError, match=r"0 or 1"):
        auroc(torch.tensor([1.0, 2.0]), torch.tensor([0, 2]))


@pytest.mark.parametrize("labels", [[0, 0], [1, 1], []])
def test_auroc_single_class(labels: list[int]) -> None:
    with pytest.raises(ValueError, match=r"only one class"):
        auroc(torch.zeros(len(labels)), torch.tensor(labels))


def test_auroc_nan_score() -> None:
    with pytest.raises(ValueError, match=r"NaN"):
        auroc(torch.tensor([float("nan"), 1.0]), torch.tensor([0, 1]))
