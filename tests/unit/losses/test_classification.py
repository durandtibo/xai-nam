from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import SIZES
from xainam.losses import BCEWithLogitsLoss, CrossEntropyLoss

#######################################
#     Tests for BCEWithLogitsLoss     #
#######################################


def test_bce_with_logits_loss() -> None:
    logits = torch.tensor([[0.0], [2.0]])
    target = torch.tensor([[1.0], [0.0]])
    # (log(2) + log(1 + exp(2))) / 2
    assert objects_are_allclose(BCEWithLogitsLoss()(logits, target), torch.tensor(1.410037624))


def test_bce_with_logits_loss_large_logits_are_finite() -> None:
    loss = BCEWithLogitsLoss()(torch.tensor([[1e4]]), torch.tensor([[0.0]]))
    assert objects_are_allclose(loss, torch.tensor(1e4))


def test_bce_with_logits_loss_compute_mean() -> None:
    mean = BCEWithLogitsLoss().compute_mean(torch.zeros(2, 1))
    assert objects_are_equal(mean, torch.tensor([[0.5], [0.5]]))


#########################################################
#     Tests for the dimensions of BCEWithLogitsLoss     #
#########################################################


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("batch_size", SIZES)
@pytest.mark.parametrize("num_outputs", SIZES)
def test_bce_with_logits_loss_dimensions(*, device: str, batch_size: int, num_outputs: int) -> None:
    prediction = torch.zeros(batch_size, num_outputs, device=device)
    loss = BCEWithLogitsLoss()(prediction, torch.ones_like(prediction))
    assert loss.shape == ()
    assert loss.dtype == torch.float32
    assert loss.device == torch.device(device)


def test_bce_with_logits_loss_num_outputs() -> None:
    assert BCEWithLogitsLoss().num_outputs is None


#####################################
#     Tests for validate_target     #
#####################################


def test_bce_with_logits_loss_validate_target() -> None:
    assert BCEWithLogitsLoss().validate_target(torch.tensor([[0.0, 0.5, 1.0]])) is None


@pytest.mark.parametrize("value", [-0.1, 1.1])
def test_bce_with_logits_loss_validate_target_out_of_range(value: float) -> None:
    with pytest.raises(ValueError, match=r"Expected targets in \[0, 1\]"):
        BCEWithLogitsLoss().validate_target(torch.tensor([[value]]))


def test_bce_with_logits_loss_validate_target_nan() -> None:
    with pytest.raises(ValueError, match=r"Expected finite targets"):
        BCEWithLogitsLoss().validate_target(torch.tensor([[float("nan")]]))


######################################
#     Tests for CrossEntropyLoss     #
######################################


def _one_hot() -> torch.Tensor:
    return torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def test_cross_entropy_loss_is_the_mean_over_the_rows() -> None:
    logits = torch.tensor([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    # (-log(e^2 / (e^2 + 2)) - log(1 / 3)) / 2
    assert objects_are_allclose(CrossEntropyLoss()(logits, _one_hot()), torch.tensor(0.6690786))


def test_cross_entropy_loss_accepts_probabilities() -> None:
    loss = CrossEntropyLoss()(torch.zeros(1, 2), torch.tensor([[0.3, 0.7]]))
    assert objects_are_allclose(loss, torch.tensor(0.6931471805599453))


def test_cross_entropy_loss_extreme_logits_are_finite() -> None:
    loss = CrossEntropyLoss()(torch.tensor([[1e4, -1e4]]), torch.tensor([[0.0, 1.0]]))
    assert objects_are_allclose(loss, torch.tensor(20000.0))


def test_cross_entropy_loss_compute_mean() -> None:
    mean = CrossEntropyLoss().compute_mean(torch.zeros(2, 4))
    assert objects_are_allclose(mean, torch.full((2, 4), 0.25))


def test_cross_entropy_loss_num_outputs() -> None:
    assert CrossEntropyLoss().num_outputs is None


@pytest.mark.parametrize("shape", [(4, 1), (4,), (4, 2, 3)])
def test_cross_entropy_loss_invalid_number_of_classes(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"prediction.ndim|number of classes"):
        CrossEntropyLoss()(torch.zeros(shape), torch.zeros(shape))


def test_cross_entropy_loss_different_shapes() -> None:
    with pytest.raises(ValueError, match=r"Expected a target of shape"):
        CrossEntropyLoss()(torch.zeros(2, 3), torch.zeros(2, 2))


@pytest.mark.parametrize(
    "target", [_one_hot(), torch.tensor([[0.25, 0.75]]), torch.tensor([[1, 0]])]
)
def test_cross_entropy_loss_validate_target_valid(target: torch.Tensor) -> None:
    assert CrossEntropyLoss().validate_target(target) is None


@pytest.mark.parametrize("target", [[[0.5, 0.4]], [[1.0, 1.0]], [[1.5, -0.5]]])
def test_cross_entropy_loss_validate_target_not_probabilities(target: list) -> None:
    with pytest.raises(ValueError, match=r"sum to one"):
        CrossEntropyLoss().validate_target(torch.tensor(target))


def test_cross_entropy_loss_validate_target_nan() -> None:
    with pytest.raises(ValueError, match=r"finite targets"):
        CrossEntropyLoss().validate_target(torch.tensor([[float("nan"), 1.0]]))


@pytest.mark.parametrize("shape", [(2, 1), (2,)])
def test_cross_entropy_loss_validate_target_without_classes(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"target.ndim|number of classes"):
        CrossEntropyLoss().validate_target(torch.ones(shape))
