r"""Test the contracts of the tasks: a per-row loss that compiles and
trains."""

from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from xainam.tasks import (
    Binary,
    Cox,
    CoxTime,
    DiscreteTime,
    EvidentialClassification,
    EvidentialRegression,
    Gaussian,
    InverseGamma,
    Multiclass,
    Regression,
    Task,
)

NUM_ROWS = 8


def _survival_target() -> torch.Tensor:
    times = torch.arange(1.0, NUM_ROWS + 1)
    return torch.stack([times, torch.ones(NUM_ROWS)], dim=1)


def _discrete_time() -> DiscreteTime:
    task = DiscreteTime(num_eval_times=3)
    task.initialize(_survival_target())
    return task


def _classes(num_classes: int) -> torch.Tensor:
    return (torch.arange(NUM_ROWS) % num_classes).float().unsqueeze(1)


CASES = [
    pytest.param(Regression(), torch.linspace(-1.0, 1.0, NUM_ROWS)[:, None], id="Regression"),
    pytest.param(Regression(2), torch.ones(NUM_ROWS, 2), id="Regression-2"),
    pytest.param(Binary(), _classes(2), id="Binary"),
    pytest.param(Multiclass(3), _classes(3), id="Multiclass"),
    pytest.param(Gaussian(), torch.linspace(-1.0, 1.0, NUM_ROWS)[:, None], id="Gaussian"),
    pytest.param(InverseGamma(), torch.linspace(0.5, 2.0, NUM_ROWS)[:, None], id="InverseGamma"),
    pytest.param(
        EvidentialRegression(),
        torch.linspace(-1.0, 1.0, NUM_ROWS)[:, None],
        id="EvidentialRegression",
    ),
    pytest.param(EvidentialClassification(3), _classes(3), id="EvidentialClassification"),
    pytest.param(Cox(), _survival_target(), id="Cox"),
    pytest.param(
        CoxTime(),
        torch.tensor([[g // 2, 1 - g % 2] for g in range(NUM_ROWS)]).float(),
        id="CoxTime",
    ),
    pytest.param(_discrete_time(), _survival_target(), id="DiscreteTime"),
]


def _outputs(task: Task) -> torch.Tensor:
    values = torch.randn(NUM_ROWS, task.num_outputs, generator=torch.Generator().manual_seed(0))
    return task.activate(values)


@pytest.fixture(autouse=True)
def _reset_compiler() -> None:
    r"""Forget the graphs of the previous tests."""
    torch._dynamo.reset()


###################################
#     Tests for the contracts     #
###################################


@pytest.mark.parametrize(("task", "target"), CASES)
def test_loss_has_one_value_per_row(task: Task, target: torch.Tensor) -> None:
    task.validate_target(target)
    assert task.loss(_outputs(task), target).shape == (NUM_ROWS,)


@pytest.mark.parametrize(("task", "target"), CASES)
def test_loss_has_finite_gradients(task: Task, target: torch.Tensor) -> None:
    outputs = _outputs(task).requires_grad_()
    (gradient,) = torch.autograd.grad(task.loss(outputs, target).mean(), outputs)
    assert gradient.isfinite().all()


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize(("task", "target"), CASES)
def test_loss_compiles_without_graph_break(task: Task, target: torch.Tensor, backend: str) -> None:
    compiled = torch.compile(task.loss, backend=backend, fullgraph=True)
    assert objects_are_allclose(
        compiled(_outputs(task), target), task.loss(_outputs(task), target), atol=1e-5
    )


@pytest.mark.parametrize(("task", "target"), CASES)
def test_initialize_has_one_value_per_output(task: Task, target: torch.Tensor) -> None:
    assert task.initialize(target).shape == (task.num_outputs,)


@pytest.mark.parametrize(("task", "target"), CASES)
def test_predict_has_one_row_per_row(task: Task, target: torch.Tensor) -> None:
    assert len(task.predict(_outputs(task))) == len(target)
