from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import SIZES
from xainam.losses import BCEWithLogitsLoss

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
