r"""Reproduce the NAM result on California Housing.

Reference: Table 1 of Neural Additive Models: Interpretable Machine
Learning with Neural Nets (
https://arxiv.org/pdf/2004.13912),
test RMSE
of 0.562 +/- 0.007 over 5 folds.

The protocol follows the paper and its reference code: 5-fold cross
validation (seed 42); for each fold, 20 random train and validation
splits of the other folds (seed 1337, 12.5% for validation), one NAM per
split with early stopping, and the ensemble of the 20 NAMs evaluated on
the held-out fold. The hyperparameters are the ones of Table A.1.

Differences: the features are scaled with the statistics of the four
training folds only, and the layers use the PyTorch initialization.

It needs the ``sklearn`` extra and downloads the dataset on the first
run. It takes a while: the folds can run in separate processes.

python benchmarks/california_housing.py --folds 0
"""

from __future__ import annotations

import argparse
import copy
import logging
import statistics

import torch

from xainam.data import MinMaxScaler
from xainam.losses import MSELoss
from xainam.metrics import rmse
from xainam.models import NAM
from xainam.penalties import OutputPenalty, WeightDecayPenalty
from xainam.training import Ensemble
from xainam.utils.imports import check_sklearn, is_sklearn_available

if is_sklearn_available():
    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import KFold, ShuffleSplit

logger: logging.Logger = logging.getLogger(__name__)

# Fixed before the first run: the result is reproduced if the mean test
# RMSE over the 5 folds is within this distance of the published value.
PUBLISHED_RMSE = 0.562
TOLERANCE = 0.02

NUM_FOLDS = 5
BATCH_SIZE = 1024
LEARNING_RATE = 0.00674
LR_DECAY = 0.995
OUTPUT_PENALTY = 0.001
WEIGHT_DECAY = 1e-6
PATIENCE = 60


def train_member(
    train: tuple[torch.Tensor, torch.Tensor],
    validation: tuple[torch.Tensor, torch.Tensor],
    *,
    seed: int,
    max_epochs: int,
) -> NAM:
    r"""Train one NAM with early stopping on the validation RMSE.

    Args:
        train: The training features and targets.
        validation: The validation features and targets.
        seed: The seed of the initialization and of the shuffling.
        max_epochs: The maximum number of epochs.

    Returns:
        The model of the best epoch, in evaluation mode.
    """
    torch.manual_seed(seed)
    features, targets = train
    model = NAM(features.shape[1], hidden_sizes=(64, 64, 32))
    loss = MSELoss()
    penalties = (OutputPenalty(OUTPUT_PENALTY), WeightDecayPenalty(WEIGHT_DECAY))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=LR_DECAY)

    best_error, best_epoch, best_state = float("inf"), 0, copy.deepcopy(model.state_dict())
    for epoch in range(max_epochs):
        model.train()
        for index in torch.randperm(features.shape[0]).split(BATCH_SIZE):
            optimizer.zero_grad()
            output = model(features[index])
            objective = loss(output.prediction, targets[index])
            for penalty in penalties:
                objective = objective + penalty(model, output.contributions)
            objective.backward()
            optimizer.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            error = rmse(model(validation[0]).prediction, validation[1]).item()
        if error < best_error:
            best_error, best_epoch, best_state = error, epoch, copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    return model.eval()


def run_fold(fold: int, *, num_members: int, max_epochs: int) -> float:
    r"""Train the ensemble of a fold and evaluate it on the held-out
    data.

    Args:
        fold: The index of the fold, from 0 to 4.
        num_members: The number of NAMs of the ensemble.
        max_epochs: The maximum number of epochs of each NAM.

    Returns:
        The test RMSE of the ensemble.

    Raises:
        MissingPackageError: if ``scikit-learn`` is not installed.
    """
    check_sklearn()
    data = fetch_california_housing()
    x = torch.from_numpy(data.data).float()
    y = torch.from_numpy(data.target).float().unsqueeze(1)
    folds = KFold(n_splits=NUM_FOLDS, shuffle=True, random_state=42).split(x)
    train_index, test_index = list(folds)[fold]
    scaler = MinMaxScaler(x.shape[1]).fit(x[train_index])
    x_train, y_train = scaler(x[train_index]), y[train_index]

    splits = ShuffleSplit(n_splits=num_members, test_size=0.125, random_state=1337)
    members = []
    for i, (fit_index, validation_index) in enumerate(splits.split(x_train)):
        member = train_member(
            (x_train[fit_index], y_train[fit_index]),
            (x_train[validation_index], y_train[validation_index]),
            seed=i,
            max_epochs=max_epochs,
        )
        members.append(member)
        logger.info("fold %d: trained member %d/%d", fold, i + 1, num_members)

    with torch.no_grad():
        prediction = Ensemble(members)(scaler(x[test_index])).prediction
    return rmse(prediction, y[test_index]).item()


def main(args: list[str] | None = None) -> None:
    r"""Run the folds and compare the result with the published one.

    Args:
        args: The command line arguments.
    """
    parser = argparse.ArgumentParser(description="Reproduce NAM on California Housing.")
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(NUM_FOLDS)))
    parser.add_argument("--num-members", type=int, default=20)
    parser.add_argument("--max-epochs", type=int, default=1000)
    options = parser.parse_args(args)

    errors = []
    for fold in options.folds:
        error = run_fold(fold, num_members=options.num_members, max_epochs=options.max_epochs)
        errors.append(error)
        logger.info("fold %d: test RMSE %.4f", fold, error)
    if len(errors) == NUM_FOLDS:
        mean = statistics.mean(errors)
        logger.info(
            "test RMSE %.4f +/- %.4f (published %.3f, tolerance %.3f): %s",
            mean,
            statistics.stdev(errors),
            PUBLISHED_RMSE,
            TOLERANCE,
            "reproduced" if abs(mean - PUBLISHED_RMSE) <= TOLERANCE else "not reproduced",
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
