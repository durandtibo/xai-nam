from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices
from torch import nn

from tests.helpers import make_generator
from xainam.models import Block, FeatureTerms
from xainam.models.blocks import _HasKLDivergence, _SelectedTerms
from xainam.shapes import (
    BaseShapeModule,
    FourierShapeModule,
    MLPShapeModule,
    SplineShapeModule,
)


class _Identity(Block):
    r"""A block whose contributions are the features."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input.unsqueeze(-1)


class _Variational(nn.Module):
    def kl_divergence(self) -> torch.Tensor:
        return torch.tensor(3.0)


def _module(num_terms: int = 2, order: int = 2) -> MLPShapeModule:
    torch.manual_seed(0)
    return MLPShapeModule(num_terms, order, 1, hidden_sizes=(4,))


###########################
#     Tests for Block     #
###########################


def test_block_terms_are_tuples() -> None:
    assert _Identity([[0], [1]]).terms == ((0,), (1,))


def test_block_has_no_weights() -> None:
    assert _Identity([(0,)]).weights() == []


def test_block_roughness_is_zero() -> None:
    assert objects_are_equal(_Identity([(0,), (1,)]).roughness(), torch.tensor([0.0, 0.0]))


def test_block_kl_is_zero_without_variational_layer() -> None:
    assert objects_are_equal(_Identity([(0,)]).kl(), torch.tensor(0.0))


def test_block_kl_sums_the_variational_layers() -> None:
    block = _Identity([(0,)])
    block.first = _Variational()
    block.second = _Variational()
    assert objects_are_equal(block.kl(), torch.tensor(6.0))


def test_has_kl_divergence_true() -> None:
    assert isinstance(_Variational(), _HasKLDivergence)


def test_has_kl_divergence_false() -> None:
    assert not isinstance(nn.Linear(2, 2), _HasKLDivergence)


##################################
#     Tests for FeatureTerms     #
##################################


def test_feature_terms_forward_selects_the_features_of_each_term() -> None:
    module = _module()
    block = FeatureTerms([(2, 0), (1, 2)], module)
    x = torch.rand(5, 3, generator=make_generator())
    expected = module(torch.stack([x[:, [2, 0]], x[:, [1, 2]]], dim=1))
    assert objects_are_equal(block(x), expected)


def test_feature_terms_weights() -> None:
    module = _module()
    groups = FeatureTerms([(0, 1), (1, 2)], module).weights()
    assert [id(parameter) for parameter, _ in groups] == [id(p) for p in module.parameters()]
    assert objects_are_equal(groups[0][1], torch.tensor([0, 1]))


@pytest.mark.parametrize("device", get_available_devices())
def test_feature_terms_device(device: str) -> None:
    block = FeatureTerms([(0, 1), (1, 2)], _module()).to(device)
    assert block(torch.zeros(4, 3, device=device)).device == torch.zeros(1, device=device).device
    assert block.weights()[0][1].device == torch.zeros(1, device=device).device


def test_feature_terms_index_is_not_saved() -> None:
    assert "index" not in FeatureTerms([(0, 1), (1, 2)], _module()).state_dict()


@pytest.mark.parametrize("terms", [[(0, 1)], [(0,), (1,)], [(0, 1), (2,)]])
def test_feature_terms_incompatible_terms(terms: list[tuple[int, ...]]) -> None:
    with pytest.raises(ValueError, match=r"The shape module computes 2 terms of order 2"):
        FeatureTerms(terms, _module())


class _Block(Block):
    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input.unsqueeze(-1)


def test_block_initialize_does_nothing() -> None:
    block = _Block([(0,)])
    block.initialize(torch.zeros(3, 1), torch.ones(3, 1, dtype=torch.bool))
    assert block.state_dict() == {}


def test_feature_terms_initialize_passes_the_features_of_the_terms() -> None:
    block = FeatureTerms([(1,)], SplineShapeModule(1, 1, num_knots=3))
    block.initialize(
        torch.tensor([[9.0, 0.0], [9.0, 1.0], [9.0, 4.0]]), torch.ones(3, 2, dtype=torch.bool)
    )
    assert objects_are_equal(
        block.shape_module.get_parameter("knots").detach(), torch.tensor([[0.0, 1.0, 4.0]])
    )


class _Recorder(SplineShapeModule):
    r"""A shape module that records the generator of ``initialize``."""

    def initialize(
        self,
        input: torch.Tensor,  # noqa: A002, ARG002
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        self.generator = generator


def test_recorder_initialize() -> None:
    module = _Recorder(1, 1)
    generator = torch.Generator()
    module.initialize(torch.zeros(1, 1, 1), generator=generator)
    assert module.generator is generator


def test_feature_terms_initialize_marks_the_values_not_observed() -> None:
    block = FeatureTerms([(0,)], SplineShapeModule(1, 1, num_knots=3))
    block.initialize(torch.tensor([[0.0], [9.0], [4.0]]), torch.tensor([[True], [False], [True]]))
    assert objects_are_equal(
        block.shape_module.get_parameter("knots").detach(), torch.tensor([[0.0, 2.0, 4.0]])
    )


def test_feature_terms_initialize_passes_the_generator() -> None:
    module = _Recorder(1, 1)
    generator = torch.Generator()
    FeatureTerms([(0,)], module).initialize(
        torch.zeros(3, 1),
        torch.ones(3, 1, dtype=torch.bool),
        generator=generator,
    )
    assert module.generator is generator


def test_block_number_of_outputs_is_unknown() -> None:
    assert _Identity([(0,)]).num_outputs is None


def test_feature_terms_number_of_outputs() -> None:
    assert FeatureTerms([(0,)], MLPShapeModule(1, 1, 3, hidden_sizes=(4,))).num_outputs == 3


def test_feature_terms_roughness_sums_the_outputs() -> None:
    torch.manual_seed(0)
    module = SplineShapeModule(2, 3, num_knots=4)
    block = FeatureTerms([(0,), (1,)], module)
    assert objects_are_allclose(block.roughness(), module.roughness().sum(dim=1))


def test_feature_terms_roughness_is_zero_without_roughness() -> None:
    block = FeatureTerms([(0, 1), (1, 2)], _module())
    assert objects_are_equal(block.roughness(), torch.tensor([0.0, 0.0]))


def test_block_select_returns_the_selected_columns() -> None:
    block = _Identity([(0,), (1,), (2,)])
    x = torch.rand(4, 3, generator=make_generator())
    assert objects_are_equal(block.select([(2,), (0,)])(x), x[:, [2, 0]].unsqueeze(-1))


def test_block_select_terms() -> None:
    assert _Identity([(0,), (1,)]).select([(1,)]).terms == ((1,),)


@pytest.mark.parametrize("training", [True, False])
def test_block_select_keeps_the_mode(training: bool) -> None:
    assert _Identity([(0,)]).train(training).select([(0,)]).training == training


def test_block_positions() -> None:
    assert _Identity([(0,), (1,), (0, 1)])._positions([[0, 1], [0]]) == [2, 0]


def test_block_positions_without_term() -> None:
    with pytest.raises(ValueError, match=r"Expected at least one term"):
        _Identity([(0,)])._positions([])


def test_block_positions_duplicate_term() -> None:
    with pytest.raises(ValueError, match=r"each one once"):
        _Identity([(0,)])._positions([(0,), (0,)])


def test_block_positions_unknown_term() -> None:
    with pytest.raises(ValueError, match=r"term"):
        _Identity([(0,)])._positions([(1,)])


def test_selected_terms_roughness() -> None:
    torch.manual_seed(0)
    block = FeatureTerms([(0,), (1,)], SplineShapeModule(2, 1, num_knots=4))
    selected = _SelectedTerms(block, [1])
    assert objects_are_allclose(selected.roughness(), block.roughness()[1:])


def test_selected_terms_has_no_weights() -> None:
    assert _SelectedTerms(FeatureTerms([(0, 1), (1, 2)], _module()), [1]).weights() == []


def test_selected_terms_is_independent_of_the_block() -> None:
    block = FeatureTerms([(0, 1), (1, 2)], _module())
    selected = _SelectedTerms(block, [1])
    x = torch.rand(4, 3, generator=make_generator())
    expected = selected(x)
    with torch.no_grad():
        for parameter in block.parameters():
            parameter.zero_()
    assert objects_are_equal(selected(x), expected)


def test_selected_terms_initialize_initializes_the_block() -> None:
    block = FeatureTerms([(0,), (1,)], SplineShapeModule(2, 1, num_knots=3))
    selected = _SelectedTerms(block, [0])
    selected.initialize(
        torch.tensor([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]),
        torch.ones(3, 2, dtype=torch.bool),
    )
    block = selected.block
    assert isinstance(block, FeatureTerms)
    assert isinstance(block.shape_module, SplineShapeModule)
    assert objects_are_equal(
        block.shape_module.knots.detach(),
        torch.tensor([[0.0, 2.0, 4.0], [1.0, 3.0, 5.0]]),
    )


def test_feature_terms_select_slices_the_parameters() -> None:
    block = FeatureTerms([(0, 1), (1, 2)], _module()).select([(1, 2)])
    assert [parameter.shape[0] for parameter, _ in block.weights()] == [1, 1, 1]


def test_feature_terms_select_keeps_the_outputs() -> None:
    block = FeatureTerms([(0, 1), (1, 2)], _module())
    x = torch.rand(4, 3, generator=make_generator())
    assert objects_are_allclose(block.select([(1, 2)])(x), block(x)[:, [1]])


class _Unsliceable(BaseShapeModule):
    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input[..., :1]


def test_feature_terms_select_with_an_unsliceable_shape_module() -> None:
    module = _Unsliceable(2, 2, 1)
    block = FeatureTerms([(0, 1), (1, 2)], module).select([(1, 2)])
    assert isinstance(block, _SelectedTerms)


@pytest.mark.parametrize("device", get_available_devices())
def test_feature_terms_select_device(device: str) -> None:
    block = FeatureTerms([(0, 1), (1, 2)], _module()).to(device).select([(1, 2)])
    assert block(torch.zeros(2, 3, device=device)).device == torch.device(device)


##################################
#     Tests for Block.config     #
##################################


def test_block_config() -> None:
    assert _Values([(0,), (1, 2)]).config() == {"terms": [[0], [1, 2]]}


def test_block_from_config() -> None:
    assert _Values.from_config({"terms": [[0], [1, 2]]}).terms == ((0,), (1, 2))


def test_feature_terms_config() -> None:
    block = FeatureTerms([(1,)], FourierShapeModule(1, 1, num_frequencies=2))
    assert block.config() == {
        "terms": [[1]],
        "shape_module": {
            "type": "FourierShapeModule",
            "num_terms": 1,
            "out_features": 1,
            "num_frequencies": 2,
            "kernel_width": [1.0],
        },
    }


def test_feature_terms_from_config() -> None:
    block = FeatureTerms([(1,)], FourierShapeModule(1, 1, num_frequencies=2))
    assert FeatureTerms.from_config(block.config()).config() == block.config()


def test_selected_terms_from_config() -> None:
    block = Block.select(FeatureTerms([(0,), (1,)], FourierShapeModule(2, 1)), [(1,)])
    other = type(block).from_config(block.config())
    assert other.terms == ((1,),)


def test_selected_terms_config() -> None:
    block = Block.select(FeatureTerms([(0,), (1,)], FourierShapeModule(2, 1)), [(1,)])
    config = block.config()
    assert config["terms"] == [[1]]
    assert config["block"]["terms"] == [[0], [1]]


class _Values(Block):
    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input.unsqueeze(-1)
