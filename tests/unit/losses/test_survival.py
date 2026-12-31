from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from tests.helpers import make_generator
from xainam.losses import BaseLoss, CoxLoss, CoxTimeLoss, IPCWBrierLoss
from xainam.losses.survival import _order_groups, _validate_flags, _validate_survival_shapes


def _outcomes() -> torch.Tensor:
    return torch.tensor([[2.0, 1.0], [1.0, 1.0], [2.0, 0.0], [3.0, 1.0]])


#######################################
#     Tests for _BaseSurvivalLoss     #
#######################################


@pytest.mark.parametrize(
    "loss",
    [CoxLoss(), CoxTimeLoss(), IPCWBrierLoss(torch.tensor([1.0, 2.0]), torch.tensor([1, 1]))],
    ids=lambda loss: type(loss).__qualname__,
)
def test_survival_loss_has_no_mean(loss: BaseLoss) -> None:
    assert not hasattr(loss, "compute_mean")


@pytest.mark.parametrize(
    "loss", [CoxLoss(), CoxTimeLoss()], ids=lambda loss: type(loss).__qualname__
)
def test_cox_losses_num_outputs(loss: BaseLoss) -> None:
    assert loss.num_outputs == 1


def test_ipcw_brier_loss_num_outputs_is_the_number_of_eval_times() -> None:
    times = torch.tensor([1.0, 2.0, 3.0, 4.0])
    loss = IPCWBrierLoss(times, torch.tensor([1, 1, 1, 1]), num_eval_times=3)
    assert loss.num_outputs == 3


#############################
#     Tests for CoxLoss     #
#############################


def test_cox_loss_equals_the_breslow_formula() -> None:
    risk = torch.tensor([0.5, -0.2, 0.1, 0.3])
    everyone = math.log(sum(math.exp(r) for r in risk.tolist()))
    from_two = math.log(math.exp(0.5) + math.exp(0.1) + math.exp(0.3))
    # The events at time 1, 2 and 3; the two samples at time 2 are in the same risk set.
    expected = ((from_two - 0.5) + (everyone + 0.2) + (0.3 - 0.3)) / 3
    assert CoxLoss()(risk.unsqueeze(1), _outcomes()).item() == pytest.approx(expected)


def test_cox_loss_does_not_depend_on_a_constant() -> None:
    risk = torch.rand(4, 1, generator=make_generator())
    assert objects_are_allclose(
        CoxLoss()(risk + 5.0, _outcomes()), CoxLoss()(risk, _outcomes()), atol=1e-5
    )


def test_cox_loss_without_events_is_zero() -> None:
    target = torch.tensor([[1.0, 0.0], [2.0, 0.0]])
    assert objects_are_equal(CoxLoss()(torch.ones(2, 1), target), torch.tensor(0.0))


def test_cox_loss_gradient_is_finite_for_large_predictions() -> None:
    risk = torch.tensor([[1000.0], [-1000.0], [0.0], [5.0]], requires_grad=True)
    CoxLoss()(risk, _outcomes()).backward()
    assert risk.grad is not None
    assert torch.isfinite(risk.grad).all()


@pytest.mark.parametrize(
    ("prediction", "target"), [((3, 2), (3, 2)), ((3,), (3, 2)), ((3, 1), (3, 1))]
)
def test_cox_loss_invalid_shapes(prediction: tuple, target: tuple) -> None:
    with pytest.raises(ValueError, match=r"shape"):
        CoxLoss()(torch.zeros(prediction), torch.zeros(target))


#################################
#     Tests for CoxTimeLoss     #
#################################


def test_cox_time_loss() -> None:
    prediction = torch.tensor([[1.0], [0.0], [2.0], [0.0], [0.0], [0.0]])
    # log(1 + exp(-1) + exp(1)) for the first group and log(3) for the second one
    expected = (math.log(1 + math.exp(-1) + math.exp(1)) + math.log(3)) / 2
    loss = CoxTimeLoss(num_controls=2)(prediction, _groups())
    assert loss.item() == pytest.approx(expected)


def _groups() -> torch.Tensor:
    return torch.tensor([[0, 1], [0, 0], [0, 0], [1, 1], [1, 0], [1, 0]])


def test_cox_time_loss_does_not_depend_on_the_order_of_the_rows() -> None:
    prediction = torch.rand(6, 1, generator=make_generator())
    order = torch.tensor([4, 2, 0, 5, 3, 1])
    loss = CoxTimeLoss(num_controls=2)
    assert objects_are_allclose(
        loss(prediction[order], _groups()[order]), loss(prediction, _groups())
    )


@pytest.mark.parametrize(
    "target",
    [
        [[0, 1], [0, 0], [1, 1], [2, 0]],
        [[0, 1], [0, 1], [1, 1], [1, 0]],
        [[0, 0], [0, 0], [1, 1], [1, 0]],
        [[0, 1], [0, 2], [1, 1], [1, 0]],
        [[0, 1], [0, 0], [0, 0], [0, 0]],
    ],
    ids=["incomplete", "two_cases", "no_case", "invalid_flag", "too_large"],
)
def test_cox_time_loss_invalid_groups(target: list) -> None:
    with pytest.raises(ValueError, match=r"Expected groups of 2 rows"):
        CoxTimeLoss()(torch.zeros(4, 1), torch.tensor(target))


def test_cox_time_loss_invalid_target_shape() -> None:
    with pytest.raises(ValueError, match=r"a target of shape"):
        CoxTimeLoss()(torch.zeros(4, 1), torch.zeros(4, 1))


def test_cox_time_loss_extra_repr() -> None:
    assert "num_controls=3" in repr(CoxTimeLoss(num_controls=3))


@pytest.mark.parametrize("shape", [(3, 1), (4, 2), (4,), (0, 1)])
def test_cox_time_loss_invalid_shape(shape: tuple) -> None:
    with pytest.raises(ValueError, match=r"Expected a prediction of shape"):
        CoxTimeLoss()(torch.zeros(shape), torch.zeros(4, 2))


def test_cox_time_loss_invalid_num_controls() -> None:
    with pytest.raises(ValueError, match=r"num_controls"):
        CoxTimeLoss(num_controls=0)


def _rows() -> torch.Tensor:
    # Three groups of two rows, spread over the rows.
    return torch.tensor([[0, 1], [1, 1], [2, 1], [0, 0], [1, 0], [2, 0]])


@pytest.mark.parametrize("batch_size", [4, 5])
def test_cox_time_loss_split_batches_keeps_whole_groups(batch_size: int) -> None:
    batches = CoxTimeLoss().split_batches(_rows(), batch_size, shuffle=False)
    assert objects_are_equal(batches, (torch.tensor([0, 3, 1, 4]), torch.tensor([2, 5])))


def test_cox_time_loss_split_batches_group_larger_than_batch_size() -> None:
    batches = CoxTimeLoss().split_batches(_rows(), 1, shuffle=False)
    assert objects_are_equal(
        batches, (torch.tensor([0, 3]), torch.tensor([1, 4]), torch.tensor([2, 5]))
    )


def test_cox_time_loss_split_batches_shuffles_the_groups() -> None:
    batches = CoxTimeLoss().split_batches(_rows(), 2, generator=make_generator())
    groups = torch.tensor([[0, 3], [1, 4], [2, 5]])
    order = torch.randperm(3, generator=make_generator())
    assert objects_are_equal(batches, tuple(groups[order]))


def test_cox_time_loss_split_batches_does_not_mutate_the_target() -> None:
    target = _rows()
    CoxTimeLoss().split_batches(target, 2)
    assert objects_are_equal(target, _rows())


@pytest.mark.parametrize("shape", [(4,), (4, 1), (4, 3)])
def test_cox_time_loss_split_batches_invalid_target_shape(shape: tuple) -> None:
    with pytest.raises(ValueError, match=r"Expected a target of shape \(num_rows, 2\)"):
        CoxTimeLoss().split_batches(torch.zeros(shape), 2)


def test_cox_time_loss_split_batches_incomplete_group() -> None:
    with pytest.raises(ValueError, match=r"Expected groups of 2 rows"):
        CoxTimeLoss().split_batches(torch.tensor([[0, 1], [0, 0], [1, 1]]), 2)


def test_cox_time_loss_split_batches_invalid_batch_size() -> None:
    with pytest.raises(ValueError, match=r"batch_size"):
        CoxTimeLoss().split_batches(_rows(), 0)


###################################
#     Tests for _order_groups     #
###################################


def test_order_groups_puts_the_case_first_in_each_group() -> None:
    target = torch.tensor([[7, 0], [3, 0], [7, 1], [3, 1]])
    assert objects_are_equal(_order_groups(target, 2), torch.tensor([3, 1, 2, 0]))


def test_order_groups_incomplete_group() -> None:
    with pytest.raises(ValueError, match=r"Expected groups of 3 rows"):
        _order_groups(torch.tensor([[0, 1], [0, 0]]), 3)


###################################
#     Tests for IPCWBrierLoss     #
###################################


def _ipcw(**kwargs: int) -> IPCWBrierLoss:
    target = _outcomes()
    return IPCWBrierLoss(target[:, 0], target[:, 1], **kwargs)


def test_ipcw_brier_loss_eval_times() -> None:
    assert objects_are_equal(_ipcw(num_eval_times=1).eval_times, torch.tensor([2.0]))


def test_ipcw_brier_loss_censoring_survival() -> None:
    # One censoring at time 2, with 3 samples at risk.
    survival = _ipcw().compute_censoring_survival(torch.tensor([0.5, 1.0, 2.0, 10.0]))
    assert objects_are_allclose(survival, torch.tensor([1.0, 1.0, 2 / 3, 2 / 3]))


def test_ipcw_brier_loss_censoring_survival_is_bounded() -> None:
    loss = IPCWBrierLoss(torch.tensor([1.0, 2.0]), torch.tensor([1, 0]), min_probability=0.1)
    assert objects_are_equal(
        loss.compute_censoring_survival(torch.tensor([5.0])), torch.tensor([0.1])
    )


def test_ipcw_brier_loss_equals_equation_6() -> None:
    loss = _ipcw(num_eval_times=1)
    logits = torch.tensor([[0.0], [1.0], [-1.0], [0.5]])
    p = logits.sigmoid().flatten().tolist()
    # At time 2: the first two samples had their event (weight G(time)), the third is censored at
    # time 2 and left out, and the last one is still at risk (weight G(2)).
    expected = ((1 - p[0]) ** 2 / (2 / 3) + (1 - p[1]) ** 2 + p[3] ** 2 / (2 / 3)) / 4
    assert loss(logits, _outcomes()).item() == pytest.approx(expected)


@pytest.mark.parametrize(
    ("prediction", "target"), [((4, 2), (4, 2)), ((4, 1), (4, 1)), ((4,), (4, 2))]
)
def test_ipcw_brier_loss_invalid_shapes(prediction: tuple, target: tuple) -> None:
    with pytest.raises(ValueError, match=r"shape"):
        _ipcw(num_eval_times=1)(torch.zeros(prediction), torch.zeros(target))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"num_eval_times": 0}, r"num_eval_times"),
        ({"min_probability": 0.0}, r"min_probability"),
        ({"min_probability": 1.5}, r"min_probability"),
    ],
)
def test_ipcw_brier_loss_invalid_argument(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        IPCWBrierLoss(torch.tensor([1.0]), torch.tensor([1]), **kwargs)


def test_ipcw_brier_loss_nan_time() -> None:
    with pytest.raises(ValueError, match=r"times without NaN"):
        IPCWBrierLoss(torch.tensor([1.0, float("nan")]), torch.tensor([1, 1]))


def test_ipcw_brier_loss_without_events() -> None:
    with pytest.raises(ValueError, match=r"at least one event"):
        IPCWBrierLoss(torch.tensor([1.0]), torch.tensor([0]))


###############################################
#     Tests for _validate_survival_shapes     #
###############################################


def test_validate_survival_shapes_valid() -> None:
    _validate_survival_shapes(torch.zeros(3, 4), torch.zeros(3, 2), num_outputs=4)


def test_validate_survival_shapes_invalid_batch_size() -> None:
    with pytest.raises(ValueError, match=r"shape"):
        _validate_survival_shapes(torch.zeros(3, 1), torch.zeros(4, 2), num_outputs=1)


#####################################
#     Tests for validate_target     #
#####################################


@pytest.mark.parametrize(
    "loss",
    [CoxLoss(), IPCWBrierLoss(torch.tensor([1.0, 2.0]), torch.tensor([1, 1]))],
    ids=["cox", "brier"],
)
def test_survival_loss_validate_target(loss: CoxLoss | IPCWBrierLoss) -> None:
    assert loss.validate_target(torch.tensor([[1.0, 1.0], [2.0, 0.0]])) is None


@pytest.mark.parametrize("value", [-1.0, 0.5, 2.0])
def test_cox_loss_validate_target_invalid_event(value: float) -> None:
    with pytest.raises(ValueError, match=r"Expected events equal to 0 or 1"):
        CoxLoss().validate_target(torch.tensor([[1.0, value]]))


def test_cox_loss_validate_target_infinite_time() -> None:
    with pytest.raises(ValueError, match=r"Expected finite targets"):
        CoxLoss().validate_target(torch.tensor([[float("inf"), 1.0]]))


def test_cox_loss_validate_target_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected a target of shape"):
        CoxLoss().validate_target(torch.zeros(3))


def test_cox_time_loss_validate_target() -> None:
    assert CoxTimeLoss().validate_target(torch.tensor([[7, 1], [7, 0]])) is None


def test_cox_time_loss_validate_target_invalid_case_flag() -> None:
    with pytest.raises(ValueError, match=r"Expected case flags equal to 0 or 1"):
        CoxTimeLoss().validate_target(torch.tensor([[0, 2]]))


#####################################
#     Tests for _validate_flags     #
#####################################


def test_validate_flags() -> None:
    assert _validate_flags(torch.tensor([[5.0, 0.0], [5.0, 1.0]]), name="flags") is None


def test_validate_flags_invalid() -> None:
    with pytest.raises(ValueError, match=r"Expected flags equal to 0 or 1"):
        _validate_flags(torch.tensor([[5.0, 3.0]]), name="flags")


@pytest.mark.parametrize("shape", [(3,), (3, 3)])
def test_validate_flags_invalid_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"Expected a target of shape"):
        _validate_flags(torch.zeros(shape), name="flags")


def _matrix_cox_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    r"""The Breslow loss computed from the matrix of the risk sets."""
    risk, times, events = prediction[:, 0], target[:, 0], target[:, 1]
    at_risk = times.unsqueeze(0) >= times.unsqueeze(1)
    log_totals = torch.where(at_risk, risk.unsqueeze(0), -torch.inf).logsumexp(dim=1)
    return ((log_totals - risk) * events).sum() / events.sum()


def _tied_data() -> tuple[torch.Tensor, torch.Tensor]:
    generator = make_generator()
    prediction = torch.randn(200, 1, generator=generator, dtype=torch.float64)
    times = torch.randint(20, (200,), generator=generator).double()
    events = torch.randint(2, (200,), generator=generator).double()
    return prediction.requires_grad_(), torch.stack([times, events], dim=1)


def test_cox_loss_with_tied_times_is_the_matrix_formula() -> None:
    prediction, target = _tied_data()
    assert objects_are_allclose(CoxLoss()(prediction, target), _matrix_cox_loss(prediction, target))


def test_cox_loss_with_tied_times_has_the_gradient_of_the_matrix_formula() -> None:
    prediction, target = _tied_data()
    gradient = torch.autograd.grad(CoxLoss()(prediction, target), prediction)[0]
    expected = torch.autograd.grad(_matrix_cox_loss(prediction, target), prediction)[0]
    assert objects_are_allclose(gradient, expected)
