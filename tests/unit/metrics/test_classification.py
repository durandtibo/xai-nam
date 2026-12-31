from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import make_generator
from xainam.metrics import accuracy, auroc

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


##############################
#     Tests for accuracy     #
##############################


def test_accuracy_class_indices() -> None:
    prediction = torch.tensor([[0.7, 0.1, 0.2], [0.2, 0.5, 0.3], [0.6, 0.3, 0.1], [0.1, 0.2, 0.7]])
    target = torch.tensor([[0.0], [1.0], [1.0], [0.0]])
    assert objects_are_equal(accuracy(prediction, target), torch.tensor(0.5))


def test_accuracy_binary() -> None:
    prediction = torch.tensor([[0.9], [0.2], [0.6], [0.4]])
    target = torch.tensor([[1.0], [0.0], [0.0], [1.0]])
    assert objects_are_equal(accuracy(prediction, target), torch.tensor(0.5))


def test_accuracy_multilabel_counts_each_value() -> None:
    prediction = torch.tensor([[0.9, 0.9], [0.1, 0.1]])
    target = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    assert objects_are_equal(accuracy(prediction, target), torch.tensor(0.75))


def test_accuracy_threshold_is_not_positive() -> None:
    assert objects_are_equal(
        accuracy(torch.tensor([[0.5]]), torch.tensor([[0.0]])), torch.tensor(1.0)
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_accuracy_dtype(dtype: torch.dtype) -> None:
    prediction = torch.eye(2, dtype=dtype)
    expected = torch.promote_types(dtype, torch.float32)
    assert accuracy(prediction, torch.eye(2)).dtype == expected


@pytest.mark.parametrize(
    ("shape", "target_shape"),
    [((3, 2), (3, 3)), ((3,), (3,)), ((3, 2), (2, 1)), ((0, 2), (0, 2))],
)
def test_accuracy_invalid_shapes(shape: tuple[int, ...], target_shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"Expected probabilities of shape"):
        accuracy(torch.zeros(shape), torch.zeros(target_shape))


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_accuracy_non_finite_score(value: float) -> None:
    with pytest.raises(ValueError, match=r"Expected finite scores and targets"):
        accuracy(torch.tensor([[value, 0.0]]), torch.tensor([[1.0, 0.0]]))


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_accuracy_non_finite_target(value: float) -> None:
    with pytest.raises(ValueError, match=r"Expected finite scores and targets"):
        accuracy(torch.tensor([[1.0, 0.0]]), torch.tensor([[value, 0.0]]))
