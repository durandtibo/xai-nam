from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import SIZES, make_generator
from xainam.data import Schema
from xainam.models import NAM, GrandSlamin
from xainam.tasks import Regression


def _model(hierarchy: str = "none") -> GrandSlamin:
    torch.manual_seed(0)
    model = GrandSlamin(
        Schema.numeric(3),
        Regression(),
        pairs=[(0, 1), (2, 1)],
        hierarchy=hierarchy,
        hidden_sizes=(4,),
    )
    # The smooth step gives the gates 0.5, 0.84375 and 1 for the main effects, 0.5 and 1 for the
    # pairs.
    with torch.no_grad():
        model.gate_weight.copy_(torch.tensor([0.0, 0.25, 1.0, 0.0, 1.0]))
    return model


#################################
#     Tests for GrandSlamin     #
#################################


def test_grand_slamin_gates() -> None:
    assert objects_are_equal(_model().gates(), torch.tensor([0.5, 0.84375, 1.0, 0.5, 1.0]))


@pytest.mark.parametrize(
    ("hierarchy", "pairs"),
    [
        ("none", [0.5, 1.0]),
        # (0.5 + 0.84375 - 0.421875) * 0.5 and (1 + 0.84375 - 0.84375) * 1.
        ("weak", [0.4609375, 1.0]),
        # 0.5 * 0.84375 * 0.5 and 1 * 0.84375 * 1.
        ("strong", [0.2109375, 0.84375]),
    ],
)
def test_grand_slamin_effective_gates(hierarchy: str, pairs: list[float]) -> None:
    assert objects_are_equal(
        _model(hierarchy).effective_gates(), torch.tensor([0.5, 0.84375, 1.0, *pairs])
    )


@pytest.mark.parametrize("hierarchy", ["none", "weak", "strong"])
def test_grand_slamin_equals_gated_na2m(hierarchy: str) -> None:
    model = _model(hierarchy)
    plain = NAM(Schema.numeric(3), Regression(), pairs=[(0, 1), (2, 1)], hidden_sizes=(4,))
    state = model.state_dict()
    # The arguments that are saved differ: a NAM has no gates.
    del state["saved_config"]
    plain.load_state_dict(state, strict=False)
    x = torch.rand(6, 3, generator=make_generator())
    expected = plain(x).contributions * model.effective_gates().unsqueeze(-1)
    assert objects_are_allclose(model(x).contributions, expected)


@pytest.mark.parametrize("hierarchy", ["weak", "strong"])
def test_grand_slamin_without_pair(hierarchy: str) -> None:
    model = GrandSlamin(
        Schema.numeric(2), Regression(), pairs=[], hierarchy=hierarchy, hidden_sizes=(4,)
    )
    assert objects_are_equal(model.effective_gates(), model.gates())


def test_grand_slamin_gate_init() -> None:
    torch.manual_seed(0)
    assert (
        GrandSlamin(Schema.numeric(20), Regression(), gamma=2.0, hidden_sizes=(4,))
        .gate_weight.abs()
        .max()
        .item()
        <= 0.02
    )


def test_grand_slamin_closed_gate_has_no_effect() -> None:
    model = _model()
    with torch.no_grad():
        model.gate_weight[0] = -1.0
    x = torch.rand(6, 3, generator=make_generator())
    assert objects_are_equal(model(x).contributions[:, 0], torch.zeros(6, 1))


def test_grand_slamin_unknown_hierarchy() -> None:
    with pytest.raises(ValueError, match=r"hierarchy"):
        GrandSlamin(Schema.numeric(2), Regression(), hierarchy="medium")


def test_grand_slamin_invalid_gamma() -> None:
    with pytest.raises(ValueError, match=r"gamma"):
        GrandSlamin(Schema.numeric(2), Regression(), gamma=0.0)


###################################################
#     Tests for the dimensions of GrandSlamin     #
###################################################


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("batch_size", SIZES)
@pytest.mark.parametrize("num_features", SIZES)
@pytest.mark.parametrize("num_outputs", SIZES)
@pytest.mark.parametrize("mode", [True, False])
def test_grand_slamin_dimensions(
    *, device: str, batch_size: int, num_features: int, num_outputs: int, mode: bool
) -> None:
    model = (
        GrandSlamin(Schema.numeric(num_features), Regression(num_outputs), hidden_sizes=(4,))
        .to(device)
        .train(mode)
    )
    output = model(torch.ones(batch_size, num_features, device=device))
    assert output.outputs.shape == (batch_size, num_outputs)
    assert output.contributions.shape == (
        batch_size,
        num_features + num_features * (num_features - 1) // 2,
        num_outputs,
    )
    assert output.outputs.dtype == torch.float32
    assert output.outputs.device == torch.device(device)


def test_grand_slamin_structural_parameters() -> None:
    model = GrandSlamin(Schema.numeric(3), Regression(), hidden_sizes=(4,))
    parameters = model.structural_parameters()
    assert len(parameters) == 2
    assert parameters[0] is model.bias
    assert parameters[1] is model.gate_weight


def test_grand_slamin_transform_contributions() -> None:
    model = GrandSlamin(Schema.numeric(2), Regression(), hidden_sizes=(4,))
    with torch.no_grad():
        model.gate_weight.copy_(torch.tensor([-10.0, 0.0, 10.0]))
    result = model.transform_contributions(torch.full((1, 3, 1), 4.0))
    assert objects_are_equal(result.detach(), torch.tensor([[[0.0], [2.0], [4.0]]]))


def test_grand_slamin_copy_terms_copies_the_gates() -> None:
    source = GrandSlamin(Schema.numeric(3), Regression(), pairs=[], hidden_sizes=(4,))
    target = GrandSlamin(Schema.numeric(3), Regression(), pairs=[(0, 1)], hidden_sizes=(4,))
    with torch.no_grad():
        source.gate_weight.fill_(5.0)
        target.gate_weight.fill_(0.0)
    target.copy_terms(source)
    assert objects_are_equal(target.gate_weight.detach(), torch.tensor([5.0, 5.0, 5.0, 0.0]))


def test_grand_slamin_copy_terms_from_a_nam_keeps_the_gates() -> None:
    source = NAM(Schema.numeric(3), Regression(), hidden_sizes=(4,))
    target = GrandSlamin(Schema.numeric(3), Regression(), pairs=[], hidden_sizes=(4,))
    before = target.gate_weight.detach().clone()
    target.copy_terms(source)
    assert objects_are_equal(target.gate_weight.detach(), before)
