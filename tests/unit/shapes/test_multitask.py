from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import make_generator
from xainam.shapes import MultitaskShapeModule
from xainam.utils.parameters import collect_structural_parameters


def _module(num_subnets: int = 3) -> MultitaskShapeModule:
    torch.manual_seed(0)
    return MultitaskShapeModule(2, 4, num_subnets=num_subnets, hidden_sizes=(5,))


##########################################
#     Tests for MultitaskShapeModule     #
##########################################


def test_multitask_shape_module_sizes() -> None:
    module = _module()
    assert module.num_terms == 2
    assert module.in_features == 1
    assert module.out_features == 4
    assert module.num_subnets == 3


@pytest.mark.parametrize("device", get_available_devices())
def test_multitask_shape_module_forward(device: str) -> None:
    module = _module().to(device)
    x = torch.rand(6, 2, 1, generator=make_generator()).to(device)
    outputs = module.network(x.repeat_interleave(3, dim=1)).reshape(6, 2, 3)
    expected = torch.einsum("bfs,fst->bft", outputs, module.task_weight)
    assert objects_are_allclose(module(x), expected)


def test_multitask_shape_module_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected an input of shape"):
        _module()(torch.zeros(4, 3, 1))


@pytest.mark.parametrize("name", ["num_terms", "out_features", "num_subnets"])
def test_multitask_shape_module_size_too_small(name: str) -> None:
    kwargs: dict[str, Any] = {"num_terms": 2, "out_features": 2, "num_subnets": 2} | {name: 0}
    with pytest.raises(ValueError, match=name):
        MultitaskShapeModule(**kwargs)


def test_multitask_shape_module_weights() -> None:
    module = _module(num_subnets=2)
    rows = module.weights()
    assert [id(p) for p, _ in rows] == [
        id(p) for p in [*module.network.parameters(), module.task_weight]
    ]
    assert objects_are_equal(rows[0][1], torch.tensor([0, 0, 1, 1]))
    assert objects_are_equal(rows[-1][1], torch.tensor([0, 1]))


def test_multitask_shape_module_weights_exclude_exu_parameters() -> None:
    module = MultitaskShapeModule(2, 1, num_subnets=2, hidden_sizes=(4,), activation="exu")
    rows = [parameter for parameter, _ in module.weights()]
    structural = collect_structural_parameters(module)
    assert not {id(p) for p in rows} & {id(p) for p in structural}


def test_multitask_select_keeps_the_outputs_of_the_terms() -> None:
    torch.manual_seed(0)
    module = MultitaskShapeModule(3, 2, num_subnets=2, hidden_sizes=(4,))
    x = torch.rand(8, 3, 1, generator=torch.Generator().manual_seed(1))
    module.initialize(x)
    module.eval()
    selected = module.select(torch.tensor([2, 0]))
    assert objects_are_allclose(selected(x[:, [2, 0]]), module(x)[:, [2, 0]])


def test_multitask_select_does_not_change_the_module() -> None:
    torch.manual_seed(0)
    module = MultitaskShapeModule(3, 2, num_subnets=2, hidden_sizes=(4,))
    selected = module.select(torch.tensor([1]))
    assert selected.num_terms == 1
    assert module.num_terms == 3


#################################################
#     Tests for MultitaskShapeModule.config     #
#################################################


def test_multitask_config() -> None:
    assert MultitaskShapeModule(2, 3, num_subnets=4, hidden_sizes=(5,)).config() == {
        "num_terms": 2,
        "out_features": 3,
        "num_subnets": 4,
        "hidden_sizes": [5],
        "activation": "relu",
        "dropout": 0.0,
    }
