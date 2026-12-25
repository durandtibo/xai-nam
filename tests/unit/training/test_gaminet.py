from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
import torch

from tests.helpers import make_generator
from xainam.losses import (
    CoxLoss,
    CoxTimeLoss,
    EvidentialClassificationLoss,
    EvidentialRegressionLoss,
    InverseGammaNLLLoss,
    IPCWBrierLoss,
    MSELoss,
    NormalNLLLoss,
)
from xainam.models import NAM, EviNAM
from xainam.penalties import MarginalClarityPenalty
from xainam.training import train_gaminet
from xainam.training.gaminet import _build_model

if TYPE_CHECKING:
    from collections.abc import Sequence

    from xainam.losses import BaseLoss
    from xainam.penalties import BasePenalty


def _data() -> tuple[torch.Tensor, torch.Tensor]:
    features = torch.rand(16, 3, generator=make_generator()) - 0.5
    return features, features[:, :1] * features[:, 1:2]


class _Recorder:
    r"""A ``fit`` function that does not train and records its calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, list[bool], list[float]]] = []

    def __call__(self, model: NAM, penalties: Sequence[BasePenalty]) -> None:
        self.calls.append(
            (
                model.num_terms,
                [p.requires_grad for p in model.blocks[0].parameters()][:1],
                [p.weight for p in penalties if isinstance(p, MarginalClarityPenalty)],
            )
        )


def _train(**kwargs: Any) -> NAM:
    x, y = _data()
    torch.manual_seed(0)
    options: dict[str, Any] = {
        "fit": _Recorder(),
        "loss": MSELoss(),
        "hidden_sizes": (4,),
        "heredity": "none",
        "tolerance": 0.0,
    }
    return train_gaminet(x, y, x, y, **(options | kwargs))


###################################
#     Tests for train_gaminet     #
###################################


def test_train_gaminet_stages() -> None:
    fit = _Recorder()
    _train(fit=fit, max_pairs=2, clarity_weight=0.3)
    # The main effects, then the pairs with frozen main effects, then the fine tuning.
    assert fit.calls == [(3, [True], []), (5, [False], [0.3]), (5, [True], [0.3])]


@pytest.mark.parametrize(
    "loss",
    [
        CoxLoss(),
        CoxTimeLoss(),
        IPCWBrierLoss(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([1, 1, 1]), num_eval_times=2),
    ],
    ids=lambda loss: type(loss).__qualname__,
)
def test_train_gaminet_loss_without_residuals(loss: BaseLoss) -> None:
    fit = _Recorder()
    with pytest.raises(TypeError, match=r"does not have the capability HasResiduals"):
        _train(fit=fit, loss=loss)
    assert fit.calls == []


@pytest.mark.parametrize(
    "loss",
    [NormalNLLLoss(), InverseGammaNLLLoss(), EvidentialRegressionLoss()],
    ids=lambda loss: type(loss).__qualname__,
)
def test_train_gaminet_builds_the_outputs_of_the_loss(loss: BaseLoss) -> None:
    x, y = _data()
    # The inverse gamma distribution only supports positive targets.
    target = y + 1.0
    torch.manual_seed(0)
    model = train_gaminet(x, target, x, target, fit=_Recorder(), loss=loss, hidden_sizes=(4,))
    assert model.num_outputs == loss.num_outputs


def test_train_gaminet_without_pair_skips_the_second_stage() -> None:
    fit = _Recorder()
    model = _train(fit=fit, max_pairs=0)
    assert [call[0] for call in fit.calls] == [3, 3]
    assert model.pairs == ()


def test_train_gaminet_keeps_a_submodule_frozen_by_fit_in_eval_mode() -> None:
    modes = []

    def fit(model: NAM, penalties: Sequence[BasePenalty]) -> None:  # noqa: ARG001
        modes.append(model.blocks[0].training)
        model.blocks[0].eval()

    _train(fit=fit, max_pairs=0)
    assert modes == [True, False]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_train_gaminet_builds_the_model_with_the_dtype_of_the_features(dtype: torch.dtype) -> None:
    x = torch.rand(32, 3, generator=make_generator(), dtype=dtype)
    model = train_gaminet(
        x,
        x[:, :1],
        x,
        x[:, :1],
        fit=_Recorder(),
        loss=MSELoss(),
        max_pairs=1,
        hidden_sizes=(4,),
    )
    assert model.bias.dtype == dtype


def test_train_gaminet_returns_trainable_parameters() -> None:
    assert all(p.requires_grad for p in _train().parameters())


def test_train_gaminet_hidden_sizes() -> None:
    assert _train(max_pairs=1).get_submodule("blocks.1.shape_module").hidden_sizes == (4,)


@pytest.mark.parametrize("name", ["max_pairs", "clarity_weight", "tolerance"])
def test_train_gaminet_negative_argument(name: str) -> None:
    with pytest.raises(ValueError, match=name.removeprefix("clarity_")):
        _train(**{name: -1})


def test_train_gaminet_unknown_heredity() -> None:
    with pytest.raises(ValueError, match=r"heredity"):
        _train(heredity="medium")


@pytest.mark.parametrize(
    ("features", "target"),
    [(torch.zeros(4), torch.zeros(4, 1)), (torch.zeros(4, 2), torch.zeros(3, 1))],
)
def test_train_gaminet_invalid_shapes(features: torch.Tensor, target: torch.Tensor) -> None:
    with pytest.raises(ValueError, match=r"Expected features of shape"):
        train_gaminet(features, target, features, target, fit=_Recorder(), loss=MSELoss())


def test_train_gaminet_appends_the_block_of_the_pairs() -> None:
    model = _train(max_pairs=2)
    assert len(model.blocks) == 2
    assert model.terms[:3] == ((0,), (1,), (2,))
    assert model.terms[3:] == model.pairs


##################################
#     Tests for _build_model     #
##################################


@pytest.mark.parametrize(
    ("loss", "num_outputs"),
    [(MSELoss(), 3), (NormalNLLLoss(), 2)],
    ids=["MSELoss", "NormalNLLLoss"],
)
def test_build_model_nam(loss: BaseLoss, num_outputs: int) -> None:
    model = _build_model(loss, 2, 3, hidden_sizes=(4,))
    assert type(model) is NAM
    assert model.num_features == 2
    assert model.num_outputs == num_outputs


def test_build_model_evidential_regression() -> None:
    model = _build_model(EvidentialRegressionLoss(), 2, 1, hidden_sizes=(4,))
    assert isinstance(model, EviNAM)
    assert model.num_classes is None
    assert model.num_outputs == 4


def test_build_model_evidential_classification() -> None:
    model = _build_model(EvidentialClassificationLoss(), 2, 3, hidden_sizes=(4,))
    assert isinstance(model, EviNAM)
    assert model.num_classes == 3
