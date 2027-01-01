from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from tests.helpers import make_generator
from xainam.tasks import Cox, CoxTime, DiscreteTime
from xainam.tasks.survival import (
    _order_groups,
    _resize_censoring,
    _validate_flags,
    _validate_groups,
)


def _outcomes() -> torch.Tensor:
    # Tied times, events and censored rows.
    times = torch.tensor([3.0, 1.0, 2.0, 2.0, 5.0, 4.0])
    events = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    return torch.stack([times, events], dim=1)


def _groups() -> torch.Tensor:
    return torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])


def _outputs(rows: int, width: int = 1) -> torch.Tensor:
    return torch.randn(rows, width, generator=make_generator())


def _discrete_time() -> DiscreteTime:
    task = DiscreteTime(num_eval_times=3)
    task.initialize(_outcomes())
    return task


#########################
#     Tests for Cox     #
#########################


def test_cox_loss_value() -> None:
    assert objects_are_allclose(Cox().loss(_outputs(6), _outcomes()).mean(), torch.tensor(1.006373))


def test_cox_loss_without_event() -> None:
    target = torch.tensor([[1.0, 0.0], [2.0, 0.0]])
    assert objects_are_equal(Cox().loss(torch.ones(2, 1), target), torch.zeros(2))


def test_cox_loss_of_censored_rows_is_zero() -> None:
    values = Cox().loss(_outputs(6), _outcomes())
    assert objects_are_equal(values[_outcomes()[:, 1] == 0], torch.zeros(2))


def test_cox_predict() -> None:
    assert objects_are_equal(Cox().predict(torch.zeros(2, 1)), torch.ones(2, 1))


def test_cox_validate_target() -> None:
    Cox().validate_target(_outcomes())


def test_cox_validate_target_incorrect_events() -> None:
    with pytest.raises(ValueError, match=r"Expected events equal to 0 or 1"):
        Cox().validate_target(torch.tensor([[1.0, 2.0]]))


#############################
#     Tests for CoxTime     #
#############################


def test_cox_time_loss_value() -> None:
    assert objects_are_allclose(
        CoxTime().loss(_outputs(4), _groups()).mean(), torch.tensor(0.745382)
    )


def test_cox_time_loss_is_on_the_rows_of_the_cases() -> None:
    values = CoxTime().loss(_outputs(4), _groups())
    assert objects_are_equal(values[_groups()[:, 1] == 0], torch.zeros(2))


def test_cox_time_predict() -> None:
    assert objects_are_equal(CoxTime().predict(torch.zeros(2, 1)), torch.ones(2, 1))


def test_cox_time_split_batches_shuffles_the_groups() -> None:
    assert objects_are_equal(
        CoxTime().split_batches(_groups(), 2, generator=make_generator()),
        (torch.tensor([1, 3]), torch.tensor([2, 0])),
    )


def test_cox_time_split_batches_keeps_the_groups() -> None:
    batches = CoxTime().split_batches(_groups(), 1, shuffle=False)
    assert objects_are_equal(batches, (torch.tensor([1, 3]), torch.tensor([2, 0])))


def test_cox_time_split_batches_invalid_batch_size() -> None:
    with pytest.raises(ValueError, match=r"batch_size"):
        CoxTime().split_batches(_groups(), 0)


def test_cox_time_split_batches_incomplete_group() -> None:
    with pytest.raises(ValueError, match=r"Expected groups of 2 rows"):
        CoxTime().split_batches(_groups()[:3], 2)


@pytest.mark.parametrize(
    ("target", "match"),
    [
        ([[0.0, 1.0]], r"Expected groups of 2 rows"),
        ([[0.0, 1.0], [0.0, 1.0]], r"Expected groups of 2 rows"),
        ([[0.0, 1.0], [0.0, 2.0]], r"Expected case flags"),
    ],
)
def test_cox_time_validate_target_incorrect(target: list, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        CoxTime().validate_target(torch.tensor(target))


def test_cox_time_extra_repr() -> None:
    assert CoxTime(num_controls=2).extra_repr() == "num_controls=2"


def test_cox_time_invalid_num_controls() -> None:
    with pytest.raises(ValueError, match=r"num_controls"):
        CoxTime(num_controls=0)


##################################
#     Tests for DiscreteTime     #
##################################


def test_discrete_time_sizes() -> None:
    task = _discrete_time()
    assert task.num_outputs == 3
    assert task.target_width == 2


def test_discrete_time_loss_value() -> None:
    loss = _discrete_time().loss(_outputs(6, 3), _outcomes()).mean()
    assert objects_are_allclose(loss, torch.tensor(0.290921))


def test_discrete_time_loss_not_initialized() -> None:
    with pytest.raises(RuntimeError, match=r"not initialized"):
        DiscreteTime(num_eval_times=3).loss(_outputs(6, 3), _outcomes())


def test_discrete_time_initialized_before_initialize() -> None:
    assert not DiscreteTime().initialized


def test_discrete_time_initialized_after_initialize() -> None:
    assert _discrete_time().initialized


def test_discrete_time_initialize_returns_zeros() -> None:
    assert objects_are_equal(
        DiscreteTime(num_eval_times=3).initialize(_outcomes()),
        torch.zeros(3),
    )


def test_discrete_time_eval_times() -> None:
    assert objects_are_equal(_discrete_time().eval_times, torch.tensor([1.75, 2.5, 3.25]))


def test_discrete_time_eval_times_of_tied_events() -> None:
    task = DiscreteTime(num_eval_times=3)
    task.initialize(torch.tensor([[2.0, 1.0], [2.0, 1.0]]))
    assert objects_are_equal(task.eval_times, torch.tensor([2.0, 2.0, 2.0]))


def test_discrete_time_initialize_does_not_modify_the_target() -> None:
    target = _outcomes()
    DiscreteTime(num_eval_times=3).initialize(target)
    assert objects_are_equal(target, _outcomes())


def test_discrete_time_state_dict_loads_into_a_new_task() -> None:
    source, task = _discrete_time(), DiscreteTime(num_eval_times=3)
    task.load_state_dict(source.state_dict())
    assert objects_are_equal(dict(task.state_dict()), dict(source.state_dict()))


def test_discrete_time_load_state_dict_of_a_new_task() -> None:
    task = _discrete_time()
    task.load_state_dict(DiscreteTime(num_eval_times=3).state_dict())
    assert not task.initialized


def test_discrete_time_compute_censoring_survival() -> None:
    task = DiscreteTime(num_eval_times=1)
    task.initialize(torch.tensor([[1.0, 0.0], [2.0, 1.0]]))
    assert objects_are_equal(
        task.compute_censoring_survival(torch.tensor([0.5, 1.5])), torch.tensor([1.0, 0.5])
    )


def test_discrete_time_predict() -> None:
    assert objects_are_equal(_discrete_time().predict(torch.zeros(1, 3)), torch.full((1, 3), 0.5))


def test_discrete_time_validate_target_incorrect_events() -> None:
    with pytest.raises(ValueError, match=r"Expected events equal to 0 or 1"):
        _discrete_time().validate_target(torch.tensor([[1.0, 2.0]]))


def test_discrete_time_without_event() -> None:
    with pytest.raises(ValueError, match=r"at least one event"):
        DiscreteTime().initialize(torch.tensor([[1.0, 0.0]]))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"num_eval_times": 0}, r"num_eval_times"),
        ({"min_probability": 0.0}, r"min_probability"),
        ({"min_probability": 2.0}, r"min_probability"),
    ],
)
def test_discrete_time_invalid(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        DiscreteTime(**kwargs)


def test_discrete_time_residuals() -> None:
    with pytest.raises(TypeError, match=r"has no residual"):
        _discrete_time().residuals(torch.zeros(6, 3), _outcomes())


@pytest.mark.parametrize("task", [Cox(), CoxTime()], ids=["Cox", "CoxTime"])
def test_cox_residuals(task: Cox | CoxTime) -> None:
    with pytest.raises(TypeError, match=r"has no residual"):
        task.residuals(torch.zeros(4, 1), _groups())


@pytest.mark.parametrize("task", [Cox(), CoxTime()], ids=["Cox", "CoxTime"])
def test_cox_metrics(task: Cox | CoxTime) -> None:
    assert objects_are_equal(task.metrics(), {})


@pytest.mark.parametrize("task", [Cox(), CoxTime()], ids=["Cox", "CoxTime"])
def test_cox_loss_wrong_output_shape(task: Cox | CoxTime) -> None:
    with pytest.raises(ValueError, match=r"Expected outputs of shape"):
        task.loss(torch.zeros(4), _groups())


def test_discrete_time_loss_wrong_output_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected outputs of shape"):
        _discrete_time().loss(torch.zeros(6, 1), _outcomes())


#######################################
#     Tests for _resize_censoring     #
#######################################


def test_resize_censoring() -> None:
    task = DiscreteTime(num_eval_times=3)
    _resize_censoring(task, {"task.censor_times": torch.zeros(4)}, "task.")
    assert task.censor_times.shape == (4,)


def test_resize_censoring_without_the_key() -> None:
    task = DiscreteTime(num_eval_times=3)
    _resize_censoring(task, {}, "")
    assert task.censor_times.shape == (0,)


#####################################
#     Tests for _validate_flags     #
#####################################


def test_validate_flags() -> None:
    _validate_flags(_outcomes(), name="events")


def test_validate_flags_incorrect() -> None:
    with pytest.raises(ValueError, match=r"Expected flags equal to 0 or 1"):
        _validate_flags(torch.tensor([[0.0, 0.5]]), name="flags")


######################################
#     Tests for _validate_groups     #
######################################


def test_validate_groups() -> None:
    _validate_groups(_groups(), 2)


def test_validate_groups_incorrect() -> None:
    with pytest.raises(ValueError, match=r"Expected groups of 3 rows"):
        _validate_groups(_groups(), 3)


###################################
#     Tests for _order_groups     #
###################################


def test_order_groups() -> None:
    assert objects_are_equal(_order_groups(_groups()), torch.tensor([1, 3, 2, 0]))
