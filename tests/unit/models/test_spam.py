from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import SIZES, make_generator
from xainam.data import Schema
from xainam.models import SPAM
from xainam.models.spam import _PolynomialTerms, _signed_sqrt
from xainam.tasks import Regression


def _model(num_outputs: int = 1, **kwargs: Any) -> SPAM:
    torch.manual_seed(0)
    return SPAM(Schema.numeric(3), Regression(num_outputs), rank=4, **kwargs)


def _inputs() -> torch.Tensor:
    return torch.rand(6, 3, generator=make_generator()) * 2 - 1


##########################
#     Tests for SPAM     #
##########################


def test_spam_terms() -> None:
    assert _model().terms == ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2))


def test_spam_of_one_feature() -> None:
    assert SPAM(Schema.numeric(1), Regression())(torch.zeros(2, 1)).contributions.shape == (2, 1, 1)


@pytest.mark.parametrize("geometric_rescaling", [True, False])
@pytest.mark.parametrize("num_outputs", [1, 3])
def test_spam_equals_the_polynomial(geometric_rescaling: bool, num_outputs: int) -> None:
    torch.manual_seed(0)
    model = SPAM(
        Schema.numeric(3), Regression(num_outputs), rank=4, geometric_rescaling=geometric_rescaling
    )
    x = _inputs()
    z = x.sign() * x.abs().sqrt() if geometric_rescaling else x
    expected = (
        model.bias
        + x @ model.get_parameter("blocks.0.linear_weight")
        + (z @ model.get_parameter("blocks.0.directions").T).square()
        @ model.get_parameter("blocks.0.singular_values")
    )
    assert objects_are_allclose(model(x).outputs, expected, atol=1e-6)


def test_spam_pair_contribution() -> None:
    model = _model(geometric_rescaling=False)
    x = _inputs()
    # The entry (0, 2) of the symmetric matrix appears twice in the quadratic form.
    entry = (
        model.get_parameter("blocks.0.singular_values")[:, 0]
        * model.get_parameter("blocks.0.directions")[:, 0]
        * model.get_parameter("blocks.0.directions")[:, 2]
    ).sum()
    assert objects_are_allclose(model(x).contributions[:, 4, 0], 2 * entry * x[:, 0] * x[:, 2])


def test_spam_basis_dropout_drops_the_interactions_in_training_mode() -> None:
    model = _model(basis_dropout=0.999999)
    contributions = model(_inputs()).contributions
    assert objects_are_equal(contributions[:, 3:].detach().abs(), torch.zeros(6, 3, 1))


def test_spam_eval_mode_is_deterministic() -> None:
    model = _model(basis_dropout=0.5, term_dropout=0.5).eval()
    assert objects_are_equal(model(_inputs()).outputs, model(_inputs()).outputs)


def test_spam_gradient_at_zero_input_is_finite() -> None:
    x = torch.zeros(2, 3, requires_grad=True)
    (gradient,) = torch.autograd.grad(_model()(x).outputs.sum(), x)
    assert torch.isfinite(gradient).all()


@pytest.mark.parametrize("device", get_available_devices())
def test_spam_device(device: str) -> None:
    model = _model().to(device)
    assert model(torch.zeros(2, 3, device=device)).outputs.device == torch.device(device)


def test_spam_reset_parameters() -> None:
    torch.manual_seed(0)
    model = _model()
    before = model.get_parameter("blocks.0.directions").detach().clone()
    model.reset_parameters()
    assert not torch.equal(model.get_parameter("blocks.0.directions"), before)


def test_spam_has_no_weights() -> None:
    assert _model().weights() == []


@pytest.mark.parametrize(
    ("name", "bound"), [("linear_weight", 0.25), ("directions", 0.25), ("singular_values", 0.1)]
)
def test_spam_reset_parameters_bounds(name: str, bound: float) -> None:
    torch.manual_seed(0)
    # The bounds are 1 / sqrt(16) and 1 / sqrt(100).
    model = SPAM(Schema.numeric(16), Regression(8), rank=100)
    value = model.get_parameter(f"blocks.0.{name}").abs().max().item()
    assert 0.9 * bound < value <= bound


def test_spam_rank_too_small() -> None:
    with pytest.raises(ValueError, match="rank"):
        SPAM(Schema.numeric(2), Regression(), rank=0)


@pytest.mark.parametrize("value", [-0.1, 1.0])
def test_spam_invalid_basis_dropout(value: float) -> None:
    with pytest.raises(ValueError, match=r"basis_dropout"):
        SPAM(Schema.numeric(2), Regression(), basis_dropout=value)


def test_spam_invalid_geometric_rescaling() -> None:
    value: Any = 1
    with pytest.raises(TypeError, match=r"geometric_rescaling"):
        SPAM(Schema.numeric(2), Regression(), geometric_rescaling=value)


##################################
#     Tests for _signed_sqrt     #
##################################


def test_signed_sqrt_values() -> None:
    assert objects_are_equal(
        _signed_sqrt(torch.tensor([-4.0, 0.0, 9.0])), torch.tensor([-2.0, 0.0, 3.0])
    )


def test_signed_sqrt_gradient_at_zero() -> None:
    x = torch.zeros(2, requires_grad=True)
    (gradient,) = torch.autograd.grad(_signed_sqrt(x).sum(), x)
    assert objects_are_equal(gradient, torch.zeros(2))


############################################
#     Tests for the dimensions of SPAM     #
############################################


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("batch_size", SIZES)
@pytest.mark.parametrize("num_features", SIZES)
@pytest.mark.parametrize("num_outputs", SIZES)
@pytest.mark.parametrize("mode", [True, False])
def test_spam_dimensions(
    *, device: str, batch_size: int, num_features: int, num_outputs: int, mode: bool
) -> None:
    model = (
        SPAM(Schema.numeric(num_features), Regression(num_outputs), rank=4).to(device).train(mode)
    )
    output = model(torch.ones(batch_size, num_features, device=device))
    assert output.outputs.shape == (batch_size, num_outputs)
    assert output.contributions.shape == (batch_size, len(model.terms), num_outputs)
    assert output.outputs.dtype == torch.float32
    assert output.outputs.device == torch.device(device)


######################################
#     Tests for _PolynomialTerms     #
######################################


def test_polynomial_terms_block() -> None:
    torch.manual_seed(0)
    block = _PolynomialTerms(3, 2, rank=4, geometric_rescaling=True, basis_dropout=0.0)
    assert block.terms == ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2))
    assert block(torch.zeros(5, 3)).shape == (5, 6, 2)
    assert block.weights() == []


def test_polynomial_terms_invalid_rank() -> None:
    with pytest.raises(ValueError, match=r"rank"):
        _PolynomialTerms(3, 1, rank=0, geometric_rescaling=True, basis_dropout=0.0)


#############################################
#     Tests for _PolynomialTerms.config     #
#############################################


def test_polynomialterms_config() -> None:
    assert _PolynomialTerms(3, 1, rank=2, geometric_rescaling=True, basis_dropout=0.0).config() == {
        "num_features": 3,
        "num_outputs": 1,
        "rank": 2,
        "geometric_rescaling": True,
        "basis_dropout": 0.0,
    }


def test_polynomialterms_from_config() -> None:
    config = _PolynomialTerms(3, 1, rank=2, geometric_rescaling=True, basis_dropout=0.0).config()
    assert _PolynomialTerms.from_config(config).config() == config
