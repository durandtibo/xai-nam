r"""Test that the functions that read data move them to the device of the
model."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.utils.tensor import get_available_devices

from tests.helpers import categorical_schema
from tests.integration.data_functions import FUNCTIONS, make_data
from xainam.data import Schema
from xainam.models import NATT, BayesNAM
from xainam.shapes import BinnedShapeModule, SplineShapeModule, TensorProductShapeModule
from xainam.tasks import Regression

if TYPE_CHECKING:
    from collections.abc import Callable

    from xainam.shapes import BaseShapeModule

#########################################################
#     Tests for CPU data and a model on the device      #
#########################################################


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("function", FUNCTIONS.values(), ids=FUNCTIONS.keys())
def test_cpu_data_with_model_on_device(
    function: Callable[[torch.Tensor, str], object], device: str
) -> None:
    torch.manual_seed(0)
    function(make_data(), device)


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("function", FUNCTIONS.values(), ids=FUNCTIONS.keys())
def test_float64_data_with_float32_model(
    function: Callable[[torch.Tensor, str], object], device: str
) -> None:
    torch.manual_seed(0)
    function(make_data().double(), device)


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize(
    "module",
    [
        SplineShapeModule(2, 1),
        BinnedShapeModule(2, 1, num_bins=4),
        TensorProductShapeModule(2, 1, 1, num_reference=8),
    ],
    ids=lambda module: type(module).__qualname__,
)
def test_initialize_shape_module_on_device_with_cpu_data(
    module: BaseShapeModule, device: str
) -> None:
    module.to(device)
    module.initialize(make_data().unsqueeze(-1))
    assert next(module.parameters()).device.type == torch.device(device).type


@pytest.mark.parametrize("device", get_available_devices())
def test_sample_contributions_are_on_the_device_of_the_input(device: str) -> None:
    model = BayesNAM(Schema.numeric(2), Regression(), hidden_sizes=(4,)).to(device)
    assert model.sample_contributions(make_data(), 2).device == torch.device("cpu")


@pytest.mark.parametrize("device", get_available_devices())
def test_compute_attention_is_on_the_device_of_the_input(device: str) -> None:
    model = NATT(categorical_schema(2, {1: 2}), Regression(), embedding_dim=4).to(device)
    cls_token, attention = model.compute_attention(make_data())
    assert cls_token.device == torch.device("cpu")
    assert attention.device == torch.device("cpu")
