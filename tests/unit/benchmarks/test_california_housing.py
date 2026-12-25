from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from benchmarks.california_housing import main, run_fold, train_member
from coola.equality import objects_are_equal
from coola.utils.imports import MissingPackageError

from tests.conftest import sklearn_available
from tests.helpers import make_generator

MODULE = "benchmarks.california_housing"


def _data(num_samples: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = make_generator()
    features = torch.rand(num_samples, 2, generator=generator)
    return features, features.sum(dim=1, keepdim=True)


##################################
#     Tests for train_member     #
##################################


def test_train_member_is_in_eval_mode() -> None:
    model = train_member(_data(16), _data(8), seed=0, max_epochs=2)
    assert not model.training


def test_train_member_is_deterministic() -> None:
    first = train_member(_data(16), _data(8), seed=1, max_epochs=2)
    second = train_member(_data(16), _data(8), seed=1, max_epochs=2)
    assert objects_are_equal(first.state_dict(), second.state_dict())


def test_train_member_without_epoch_returns_the_initial_model() -> None:
    model = train_member(_data(16), _data(8), seed=0, max_epochs=0)
    assert objects_are_equal(model.bias.detach(), torch.zeros(1))


##############################
#     Tests for run_fold     #
##############################


@sklearn_available
def test_run_fold() -> None:
    features, targets = _data(40)
    dataset = SimpleNamespace(data=features.numpy(), target=targets[:, 0].numpy())
    with patch(f"{MODULE}.fetch_california_housing", return_value=dataset):
        error = run_fold(0, num_members=2, max_epochs=1)
    assert error > 0.0


def test_run_fold_without_sklearn() -> None:
    with (
        patch(f"{MODULE}.check_sklearn", side_effect=MissingPackageError("missing sklearn")),
        pytest.raises(MissingPackageError, match=r"missing sklearn"),
    ):
        run_fold(0, num_members=1, max_epochs=1)


##########################
#     Tests for main     #
##########################


@pytest.mark.parametrize(("error", "verdict"), [(0.57, ": reproduced"), (0.6, ": not reproduced")])
def test_main_compares_with_the_published_value(
    error: float, verdict: str, caplog: pytest.LogCaptureFixture
) -> None:
    with patch(f"{MODULE}.run_fold", return_value=error), caplog.at_level(logging.INFO):
        main([])
    assert caplog.messages[-1].endswith(verdict)


def test_main_with_some_folds_gives_no_verdict(caplog: pytest.LogCaptureFixture) -> None:
    with patch(f"{MODULE}.run_fold", return_value=0.5), caplog.at_level(logging.INFO):
        main(["--folds", "1"])
    assert caplog.messages == ["fold 1: test RMSE 0.5000"]
