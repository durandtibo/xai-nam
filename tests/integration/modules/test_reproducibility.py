from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import as_table, make_generator
from tests.registry import MODEL_CASES, ModuleCase
from xainam.data import Schema
from xainam.models import NODEGAM, BayesNAM
from xainam.tasks import Regression
from xainam.training import fit

#######################################
#     Tests for reproducibility     #
#######################################


def _train(case: ModuleCase, device: str) -> list[torch.Tensor]:
    r"""Build a model with the seed 0, train it for 20 steps and return
    its state."""
    torch.manual_seed(0)
    model = case.build().to(device).train()
    x = case.make_input().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(20):
        optimizer.zero_grad()
        model(x).outputs.square().mean().backward()
        optimizer.step()
    return [value.cpu() for value in model.state_dict().values()]


@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_training_twice_gives_the_same_model_on_cpu(case: ModuleCase) -> None:
    assert objects_are_equal(_train(case, "cpu"), _train(case, "cpu"))


@pytest.mark.parametrize("device", [d for d in get_available_devices() if d != "cpu"])
@pytest.mark.parametrize("case", MODEL_CASES, ids=repr)
def test_training_twice_gives_close_models_on_accelerators(case: ModuleCase, device: str) -> None:
    assert objects_are_allclose(_train(case, device), _train(case, device), atol=1e-4, rtol=1e-4)


def _sample(seed: int) -> torch.Tensor:
    torch.manual_seed(0)
    model = next(c for c in MODEL_CASES if c.name == "BayesNAM-1").build()
    assert isinstance(model, BayesNAM)
    x = torch.rand(5, 3, generator=make_generator())
    return model.sample_contributions(x, num_samples=3, generator=make_generator(seed))


def test_bayes_nam_samples_with_the_same_generator_are_equal() -> None:
    assert objects_are_equal(_sample(1), _sample(1))


def test_bayes_nam_samples_with_different_generators_differ() -> None:
    assert not torch.equal(_sample(1), _sample(2))


def _initialized_state(global_seed: int) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    model = next(c for c in MODEL_CASES if c.name == "NODEGAM-None-1").build()
    assert isinstance(model, NODEGAM)
    torch.manual_seed(global_seed)
    model.initialize(
        as_table(model, torch.rand(50, 3, generator=make_generator())), generator=make_generator(1)
    )
    return model.state_dict()


def test_node_gam_initialization_with_a_generator_ignores_the_global_seed() -> None:
    assert objects_are_equal(_initialized_state(1), _initialized_state(2))


def _fitted_predictions(global_seed: int) -> list[torch.Tensor]:
    torch.manual_seed(0)
    # Without dropout, which draws from the global generator during the training.
    model = NODEGAM(Schema.numeric(3), Regression(), num_layers=2, num_trees=8, depth=2)
    torch.manual_seed(global_seed)
    x = torch.rand(50, 3, generator=make_generator())
    y = x.sum(dim=1, keepdim=True)
    fit(model, as_table(model, x, y), max_epochs=1, generator=make_generator(1))
    return [model.scaler.data_min, model.eval()(x).outputs]


def test_fit_initialization_with_a_generator_ignores_the_global_seed() -> None:
    assert objects_are_equal(_fitted_predictions(1), _fitted_predictions(2))
