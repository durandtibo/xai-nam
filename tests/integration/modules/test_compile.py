r"""Test that every case of the registry can be compiled with
``torch.compile``."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_allclose
from torch import nn

from tests.integration.modules.utils import disable_randomness, flatten_output
from tests.registry import CASES, ModuleCase
from xainam.models import NODEGAM

if TYPE_CHECKING:
    from collections.abc import Callable

BACKENDS = ["aot_eager", "inductor"]


@pytest.fixture(autouse=True)
def _reset_compiler() -> None:
    r"""Forget the graphs of the previous tests."""
    torch._dynamo.reset()


def _build(case: ModuleCase) -> nn.Module:
    torch.manual_seed(0)
    return case.build()


def _backward(
    function: Callable[[torch.Tensor], object], module: nn.Module, x: torch.Tensor
) -> tuple[tuple[torch.Tensor, ...], list[torch.Tensor]]:
    r"""Run a forward and a backward pass of the sum of the outputs, and
    return the outputs and the gradients of the input and parameters."""
    torch.manual_seed(1)
    module.zero_grad()
    inputs = x.clone().requires_grad_()
    outputs = flatten_output(function(inputs))
    torch.stack([output.sum() for output in outputs]).sum().backward()
    gradients = [p.grad.clone() for p in module.parameters() if p.grad is not None]
    if inputs.grad is not None:
        gradients.append(inputs.grad)
    return tuple(output.detach().clone() for output in outputs), gradients


#################################
#     Tests for the graphs      #
#################################


@pytest.mark.parametrize("case", CASES, ids=repr)
def test_compile_without_graph_break(case: ModuleCase) -> None:
    module = _build(case).eval()
    x = case.make_input()
    compiled = torch.compile(module, backend="aot_eager", fullgraph=True)
    assert objects_are_allclose(flatten_output(compiled(x)), flatten_output(module(x)))


@pytest.mark.parametrize("case", CASES, ids=repr)
def test_compile_batch_sizes_need_at_most_two_graphs(case: ModuleCase) -> None:
    graphs = []

    def count(graph: torch.fx.GraphModule, _inputs: object) -> Callable:
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(_build(case).eval(), backend=count, fullgraph=True)
    x = case.make_input()
    compiled(x)
    compiled(torch.cat([x, x]))
    compiled(torch.cat([x, x, x]))
    compiled(torch.cat([x, x, x, x]))
    # The first size is specialized, then the batch dimension is dynamic.
    assert len(graphs) <= 2


###################################
#     Tests for the training      #
###################################


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case", CASES, ids=repr)
def test_compile_training_runs(case: ModuleCase, backend: str) -> None:
    module = _build(case).train()
    compiled = torch.compile(module, backend=backend, fullgraph=True)
    outputs, _ = _backward(compiled, module, case.make_input())
    assert all(torch.isfinite(output).all() for output in outputs)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case", CASES, ids=repr)
def test_compile_training_matches_eager(case: ModuleCase, backend: str) -> None:
    # In float64, so the rounding of ``inductor`` does not hide a wrong value.
    module = disable_randomness(_build(case).train()).double()
    x = case.make_input()
    x = x.double() if x.is_floating_point() else x
    state = copy.deepcopy(module.state_dict())
    expected = _backward(module, module, x)
    module.load_state_dict(state)
    compiled = torch.compile(module, backend=backend, fullgraph=True)
    assert objects_are_allclose(_backward(compiled, module, x), expected, atol=1e-10, rtol=1e-8)


#####################################
#     Tests for the evaluation      #
#####################################


@pytest.mark.parametrize("case", CASES, ids=repr)
def test_compile_inductor_evaluation_matches_eager(case: ModuleCase) -> None:
    module = _build(case).eval()
    x = case.make_input()
    compiled = torch.compile(module, backend="inductor", fullgraph=True)
    assert objects_are_allclose(
        flatten_output(compiled(x)), flatten_output(module(x)), atol=1e-5, rtol=1e-4
    )


#########################################
#     Tests for stateful training       #
#########################################


@pytest.mark.parametrize("backend", BACKENDS)
def test_compile_node_gam_gradient_uses_the_temperature_of_the_step(backend: str) -> None:
    torch.manual_seed(0)
    # A short annealing, so the temperatures of two steps are very different.
    model = NODEGAM(3, num_layers=2, num_trees=8, depth=2, anneal_steps=2)
    x = torch.rand(5, 3)
    reference = copy.deepcopy(model)
    expected = _backward(reference, reference, x)
    compiled = torch.compile(model, backend=backend, fullgraph=True)
    assert objects_are_allclose(_backward(compiled, model, x), expected, atol=1e-5, rtol=1e-4)
