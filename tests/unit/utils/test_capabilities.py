from __future__ import annotations

from typing import Any

import pytest
import torch
from torch import nn

from xainam.data import MinMaxScaler
from xainam.losses import CoxLoss, MSELoss
from xainam.utils.capabilities import (
    HasGates,
    HasInverseTransform,
    HasLinearFeatures,
    HasMean,
    HasRoughness,
    HasTermParameters,
    HasTerms,
    HasVariationalLayers,
    _modules,
    has_capability,
    require_capability,
)


class _Model(nn.Module):
    r"""A module with all the attributes of the capabilities."""

    def __init__(self, parameters: int = 1) -> None:
        super().__init__()
        self.num_features = 1
        self.terms = ((0,),)
        self.layer = _Variational()
        self.parameters_per_term = parameters

    def term_parameters(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [(torch.zeros(1), torch.zeros(1))] * self.parameters_per_term

    def compute_roughness(self) -> torch.Tensor:
        return torch.zeros(1)

    def gates(self) -> torch.Tensor:
        return torch.zeros(1)

    def compute_linear_features(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input.unsqueeze(-1)

    def linear_weight(self) -> torch.Tensor:
        return torch.zeros(1, 1, 1)


class _Variational(nn.Module):
    def kl_divergence(self) -> torch.Tensor:
        return torch.zeros(())


CAPABILITIES = [
    HasGates,
    HasLinearFeatures,
    HasRoughness,
    HasTermParameters,
    HasTerms,
    HasVariationalLayers,
]

####################################
#     Tests for has_capability     #
####################################


@pytest.mark.parametrize("capability", CAPABILITIES)
def test_has_capability_true(capability: type) -> None:
    assert has_capability(_Model(), capability)


@pytest.mark.parametrize("capability", CAPABILITIES)
def test_has_capability_false(capability: type) -> None:
    assert not has_capability(nn.Linear(1, 1), capability)


def test_has_capability_without_term_parameters() -> None:
    assert not has_capability(_Model(parameters=0), HasTermParameters)


def test_has_capability_unknown_capability() -> None:
    capability: Any = int
    with pytest.raises(ValueError, match=r"capability"):
        has_capability(_Model(), capability)


########################################
#     Tests for require_capability     #
########################################


@pytest.mark.parametrize("capability", CAPABILITIES)
def test_require_capability_returns_the_model(capability: type) -> None:
    model = _Model()
    assert require_capability(model, capability) is model


@pytest.mark.parametrize(
    ("capability", "match"),
    [
        (HasGates, r"Linear does not have the capability HasGates: it has no gates method"),
        (HasLinearFeatures, r"HasLinearFeatures: its contributions are not linear"),
        (HasRoughness, r"HasRoughness: it has no module with a compute_roughness method"),
        (HasTermParameters, r"HasTermParameters: it has no parameters specific to each term"),
        (HasTerms, r"HasTerms: it is not an additive model"),
        (HasVariationalLayers, r"HasVariationalLayers: it has no variational layer"),
    ],
)
def test_require_capability_missing(capability: type, match: str) -> None:
    with pytest.raises(TypeError, match=match):
        require_capability(nn.Linear(1, 1), capability)


##############################
#     Tests for _modules     #
##############################


def test_modules_of_a_module() -> None:
    model = nn.Sequential(nn.ReLU())
    assert _modules(model) == [model, model[0]]


def test_modules_of_another_object() -> None:
    model = object()
    assert _modules(model) == [model]


def test_has_capability_mean_of_a_loss() -> None:
    assert has_capability(MSELoss(), HasMean)


def test_has_capability_mean_of_a_survival_loss() -> None:
    assert not has_capability(CoxLoss(), HasMean)


def test_require_capability_mean_missing() -> None:
    match = r"CoxLoss does not have the capability HasMean: it has no compute_mean"
    with pytest.raises(TypeError, match=match):
        require_capability(CoxLoss(), HasMean)


def test_has_capability_inverse_transform_of_a_scaler() -> None:
    assert has_capability(MinMaxScaler(1), HasInverseTransform)


def test_require_capability_inverse_transform_missing() -> None:
    with pytest.raises(TypeError, match=r"it has no inverse_transform method"):
        require_capability(object(), HasInverseTransform)


def test_require_capability_names_a_nested_class() -> None:
    class Outer:
        class Inner:
            pass

    with pytest.raises(TypeError, match=r"Outer\.Inner does not have the capability HasTerms"):
        require_capability(Outer.Inner(), HasTerms)
