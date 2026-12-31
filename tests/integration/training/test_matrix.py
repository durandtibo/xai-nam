r"""Train every model case with ``fit`` with each loss that suits its
number of outputs.

``Ensemble`` is the exception: ``fit`` rejects it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from tests.helpers import make_generator
from tests.registry import MODEL_CASES
from xainam.data import sample_risk_sets
from xainam.losses import (
    BCEWithLogitsLoss,
    CoxLoss,
    CoxTimeLoss,
    CrossEntropyLoss,
    EvidentialClassificationLoss,
    EvidentialRegressionLoss,
    InverseGammaNLLLoss,
    IPCWBrierLoss,
    MSELoss,
    NormalNLLLoss,
)
from xainam.models import AdditiveModel, Ensemble, EviNAM
from xainam.training import fit

if TYPE_CHECKING:
    from tests.registry import ModuleCase
    from xainam.losses import BaseLoss

_NUM_SAMPLES = 16


def _uniform(num_columns: int) -> torch.Tensor:
    return torch.rand(_NUM_SAMPLES, num_columns, generator=make_generator())


def _outcomes() -> torch.Tensor:
    times = torch.arange(1.0, _NUM_SAMPLES + 1) / _NUM_SAMPLES
    return torch.stack([times, torch.ones(_NUM_SAMPLES)], dim=1)


def _build(case: ModuleCase) -> AdditiveModel:
    model = case.build()
    assert isinstance(model, AdditiveModel)
    return model


def _losses(model: AdditiveModel) -> dict[str, tuple[BaseLoss, torch.Tensor]]:
    r"""Return the losses that suit a number of outputs, with their
    targets.

    The evidential losses need the outputs of an ``EviNAM``.
    ``CoxTimeLoss`` has no target here: its rows and target are built
    from the features.
    """
    num_outputs = model.num_outputs
    outcomes = _outcomes()
    ipcw = IPCWBrierLoss(outcomes[:, 0], outcomes[:, 1], num_eval_times=num_outputs)
    losses = {
        "mse": (MSELoss(), _uniform(num_outputs)),
        "bce": (BCEWithLogitsLoss(), _uniform(num_outputs).round()),
        "ipcw": (ipcw, outcomes),
    }
    if num_outputs > 1:
        classes = torch.arange(_NUM_SAMPLES) % num_outputs
        losses["cross_entropy"] = (
            CrossEntropyLoss(),
            torch.nn.functional.one_hot(classes, num_outputs).float(),
        )
    if num_outputs == 1:
        losses["cox"] = (CoxLoss(), outcomes)
        losses["cox_time"] = (CoxTimeLoss(num_controls=3), outcomes)
    if num_outputs == 2:
        losses["normal"] = (NormalNLLLoss(), _uniform(1))
        losses["inverse_gamma"] = (InverseGammaNLLLoss(), _uniform(1) + 0.1)
    if isinstance(model, EviNAM) and num_outputs == 3:
        classes = torch.arange(_NUM_SAMPLES) % 3
        losses["evidential_classification"] = (
            EvidentialClassificationLoss(),
            torch.nn.functional.one_hot(classes, 3).float(),
        )
    if isinstance(model, EviNAM) and num_outputs == 4:
        losses["evidential_regression"] = (EvidentialRegressionLoss(), _uniform(1))
    return losses


_TRAINABLE_CASES = [case for case in MODEL_CASES if not isinstance(_build(case), Ensemble)]

_CASES = [
    pytest.param(case, name, id=f"{case.name}-{name}")
    for case in _TRAINABLE_CASES
    for name in _losses(_build(case))
]


@pytest.mark.parametrize(("case", "name"), _CASES)
def test_fit_trains_every_model(case: ModuleCase, name: str) -> None:
    torch.manual_seed(0)
    model = _build(case)
    loss, target = _losses(model)[name]
    features = torch.rand(_NUM_SAMPLES, case.shape[1], generator=make_generator())
    if name == "cox_time":
        # The last column of the rows is the time of the case.
        features, target, _ = sample_risk_sets(
            features[:, :-1],
            target[:, 0],
            target[:, 1],
            num_controls=3,
            generator=make_generator(),
        )
    # ``batch_size`` is not a multiple of the size of a group.
    history = fit(model, features, target, loss=loss, max_epochs=1, batch_size=10)
    assert torch.tensor(history[0]["train_loss"]).isfinite()


@pytest.mark.parametrize("case", [c for c in MODEL_CASES if c not in _TRAINABLE_CASES], ids=repr)
def test_fit_rejects_an_ensemble(case: ModuleCase) -> None:
    features = torch.rand(_NUM_SAMPLES, case.shape[1], generator=make_generator())
    with pytest.raises(TypeError, match=r"fit does not train an Ensemble"):
        fit(_build(case), features, _uniform(1), loss=MSELoss(), max_epochs=1)


@pytest.mark.parametrize("case", _TRAINABLE_CASES, ids=repr)
def test_fit_rejects_a_loss_with_another_number_of_outputs(case: ModuleCase) -> None:
    model = _build(case)
    outcomes = _outcomes()
    loss = IPCWBrierLoss(outcomes[:, 0], outcomes[:, 1], num_eval_times=model.num_outputs + 1)
    features = torch.rand(_NUM_SAMPLES, case.shape[1], generator=make_generator())
    with pytest.raises(ValueError, match=r"IPCWBrierLoss needs a model with"):
        fit(model, features, outcomes, loss=loss, max_epochs=1)
