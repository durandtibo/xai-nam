from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_equal

from tests.helpers import make_generator
from xainam.models import AdditiveModel, FeatureTerms, TermBlock
from xainam.shapes import BinnedShapeModule, MLPShapeModule, SplineShapeModule

NAN = float("nan")


class _Identity(TermBlock):
    r"""A block whose contributions are the features of its terms."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input[:, [term[0] for term in self.terms]].unsqueeze(-1)

    def term_parameters(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [(torch.zeros(len(self.terms)), torch.arange(len(self.terms)))]


class _Handles(_Identity):
    r"""A block that replaces the missing values itself."""

    handles_missing = True

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return torch.nan_to_num(super().forward(input), nan=7.0)


def _model() -> AdditiveModel:
    return AdditiveModel(3, [_Identity([(2,)]), _Identity([(0,), (1,)])])


###################################
#     Tests for AdditiveModel     #
###################################


def test_additive_model_terms_are_those_of_the_blocks() -> None:
    assert _model().terms == ((2,), (0,), (1,))


def test_additive_model_concatenates_the_blocks() -> None:
    output = _model()(torch.tensor([[1.0, 2.0, 3.0]]))
    assert objects_are_equal(output.contributions, torch.tensor([[[3.0], [1.0], [2.0]]]))
    assert objects_are_equal(output.prediction.detach(), torch.tensor([[6.0]]))


def test_additive_model_accepts_an_iterable_of_blocks() -> None:
    assert AdditiveModel(1, iter([_Identity([(0,)])])).num_terms == 1


def test_additive_model_term_parameters_are_shifted() -> None:
    indices = [terms for _, terms in _model().term_parameters()]
    assert objects_are_equal(indices, [torch.tensor([0]), torch.tensor([1, 2])])


def test_additive_model_blocks() -> None:
    blocks = [_Identity([(0,)])]
    assert AdditiveModel(1, blocks)._blocks() == blocks


def test_additive_model_without_block() -> None:
    with pytest.raises(ValueError, match=r"at least one term"):
        AdditiveModel(2, [])


def test_additive_model_feature_out_of_range() -> None:
    with pytest.raises(ValueError, match=r"feature index"):
        AdditiveModel(2, [_Identity([(2,)])])


def test_additive_model_wrong_number_of_outputs() -> None:
    model = AdditiveModel(2, [_Identity([(0,)])], num_outputs=2)
    with pytest.raises(ValueError, match=r"Expected contributions of shape \(batch_size, 1, 2\)"):
        model(torch.zeros(3, 2))


def test_additive_model_missing_values() -> None:
    model = _model()
    model.enable_missing_values()
    with torch.no_grad():
        assert model.missing_values is not None
        model.missing_values.fill_(9.0)
    output = model(torch.tensor([[NAN, 2.0, 3.0]]))
    assert objects_are_equal(output.contributions.detach(), torch.tensor([[[3.0], [9.0], [2.0]]]))


def test_additive_model_block_that_handles_missing_values() -> None:
    model = AdditiveModel(2, [_Handles([(0,)]), _Identity([(1,)])])
    model.enable_missing_values()
    output = model(torch.tensor([[NAN, NAN]]))
    assert objects_are_equal(output.contributions.detach(), torch.tensor([[[7.0], [0.0]]]))


def test_additive_model_missing_values_without_enabling() -> None:
    output = _model()(torch.tensor([[1.0, 2.0, NAN]]))
    assert torch.isnan(output.contributions[0, 0]).all()


def test_additive_model_compute_contributions_hides_the_missing_values() -> None:
    model = _model()
    model.enable_missing_values()
    result = model.compute_contributions(torch.tensor([[NAN, 2.0, 3.0]]))
    assert objects_are_equal(result, torch.tensor([[[3.0], [0.0], [2.0]]]))


def test_additive_model_get_shape_module() -> None:
    module = SplineShapeModule(1, 1)
    model = AdditiveModel(1, [FeatureTerms([(0,)], module)])
    assert model._get_shape_module(SplineShapeModule) is module


def test_additive_model_get_shape_module_of_another_type() -> None:
    model = AdditiveModel(1, [FeatureTerms([(0,)], BinnedShapeModule(1, 1, num_bins=4))])
    with pytest.raises(TypeError, match=r"Expected a MLPShapeModule"):
        model._get_shape_module(MLPShapeModule)


def test_additive_model_invalid_feature_dropout() -> None:
    value: Any = 1.0
    with pytest.raises(ValueError, match=r"p"):
        AdditiveModel(1, [_Identity([(0,)])], feature_dropout=value)


def test_additive_model_state_dict_round_trip() -> None:
    torch.manual_seed(0)
    source = AdditiveModel(2, [FeatureTerms([(0,), (1,)], MLPShapeModule(2, 1, 1))])
    target = AdditiveModel(2, [FeatureTerms([(0,), (1,)], MLPShapeModule(2, 1, 1))])
    target.load_state_dict(source.state_dict())
    x = torch.rand(4, 2, generator=make_generator())
    assert objects_are_equal(tuple(target(x)), tuple(source(x)))


##################################
#     Tests for append_block     #
##################################


def test_append_block_adds_the_terms_after_the_existing_ones() -> None:
    model = _model()
    model.append_block(_Identity([(0,)]))
    assert model.terms == ((2,), (0,), (1,), (0,))
    output = model(torch.tensor([[1.0, 2.0, 3.0]]))
    assert objects_are_equal(output.prediction.detach(), torch.tensor([[7.0]]))


def test_append_block_keeps_the_switched_off_terms() -> None:
    model = _model()
    model.switch_off([1], torch.tensor([[5.0, 0.0, 0.0]]))
    model.append_block(_Identity([(0,)]))
    assert model.active_terms == (0, 2, 3)
    assert objects_are_equal(model.constants, torch.tensor([[0.0], [5.0], [0.0], [0.0]]))


def test_append_block_extends_the_missing_values() -> None:
    model = _model()
    model.enable_missing_values()
    assert model.missing_values is not None
    with torch.no_grad():
        model.missing_values.fill_(9.0)
    model.append_block(_Identity([(0,)]))
    output = model(torch.tensor([[NAN, 2.0, 3.0]]))
    assert objects_are_equal(
        output.contributions.detach(), torch.tensor([[[3.0], [9.0], [2.0], [0.0]]])
    )


def test_append_block_that_handles_missing_values() -> None:
    model = _model()
    model.enable_missing_values()
    model.append_block(_Handles([(0,)]))
    output = model(torch.tensor([[NAN, 2.0, 3.0]]))
    assert output.contributions[0, 3].item() == 7.0


def test_append_block_converts_the_block_to_the_dtype_of_the_model() -> None:
    model = AdditiveModel(1, [FeatureTerms([(0,)], MLPShapeModule(1, 1, 1))]).double()
    model.append_block(FeatureTerms([(0,)], MLPShapeModule(1, 1, 1)))
    assert model(torch.zeros(2, 1, dtype=torch.float64)).prediction.dtype == torch.float64


def test_append_block_feature_out_of_range() -> None:
    model = _model()
    with pytest.raises(ValueError, match=r"feature index"):
        model.append_block(_Identity([(3,)]))
    assert model.num_terms == 3
    assert len(model.blocks) == 2
