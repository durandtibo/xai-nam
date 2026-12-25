from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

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
from xainam.models import NA2M
from xainam.penalties import MarginalClarityPenalty
from xainam.training import train_gaminet
from xainam.training.gaminet import _add_pairs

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

    def __call__(self, model: NA2M, penalties: Sequence[BasePenalty]) -> None:
        self.calls.append(
            (
                model.num_terms,
                [p.requires_grad for p in model.main_module.parameters()][:1],
                [p.weight for p in penalties if isinstance(p, MarginalClarityPenalty)],
            )
        )


def _train(**kwargs: Any) -> NA2M:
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
        # With two evaluation times, the outputs have the shape of the survival targets.
        IPCWBrierLoss(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([1, 1, 1]), num_eval_times=2),
        NormalNLLLoss(),
        InverseGammaNLLLoss(),
        EvidentialRegressionLoss(),
        EvidentialClassificationLoss(),
    ],
    ids=lambda loss: type(loss).__name__,
)
def test_train_gaminet_unsupported_loss(loss: BaseLoss) -> None:
    fit = _Recorder()
    with pytest.raises(ValueError, match=r"train_gaminet does not support"):
        _train(fit=fit, loss=loss)
    assert fit.calls == []


def test_train_gaminet_without_pair_skips_the_second_stage() -> None:
    fit = _Recorder()
    model = _train(fit=fit, max_pairs=0)
    assert [call[0] for call in fit.calls] == [3, 3]
    assert model.pairs == ()


def test_train_gaminet_keeps_a_submodule_frozen_by_fit_in_eval_mode() -> None:
    modes = []

    def fit(model: NA2M, penalties: Sequence[BasePenalty]) -> None:  # noqa: ARG001
        modes.append(model.main_module.training)
        model.main_module.eval()

    _train(fit=fit, max_pairs=0)
    assert modes == [True, False]


def test_train_gaminet_returns_a_centered_model() -> None:
    assert _train().is_centered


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
    assert _train(max_pairs=1).main_module.hidden_sizes == (4,)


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


################################
#     Tests for _add_pairs     #
################################


def _main_model() -> NA2M:
    torch.manual_seed(0)
    model = NA2M(3, pairs=(), hidden_sizes=(4,))
    model.center(_data()[0])
    model.set_active_terms([0, 2])
    return model


def test_add_pairs_terms() -> None:
    model = _add_pairs(_main_model(), [(0, 1)], hidden_sizes=(4,))
    assert model.terms == ((0,), (1,), (2,), (0, 1))
    assert model.active_terms == (0, 2, 3)


def test_add_pairs_keeps_the_main_effects() -> None:
    main = _main_model()
    model = _add_pairs(main, [(0, 1)], hidden_sizes=(4,))
    x = _data()[0]
    assert objects_are_allclose(model(x).contributions[:, :3], main(x).contributions)
    assert objects_are_equal(model.bias, main.bias)
    assert model.is_centered


def test_add_pairs_keeps_the_dtype() -> None:
    assert _add_pairs(_main_model().double(), [(0, 1)], hidden_sizes=(4,)).bias.dtype == (
        torch.float64
    )
