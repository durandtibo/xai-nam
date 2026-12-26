r"""Train a small NAM in a few seconds and check that it works.

The data are generated from known functions of the features, so the
test error can be compared with the noise level and each learned shape
function with the true one. The script exits with an error if the model
did not learn them. It only needs ``torch`` and runs on the CPU:

python examples/nam_quickstart.py
"""

from __future__ import annotations

import logging
import time

import torch

from xainam.data import make_additive_data
from xainam.losses import MSELoss
from xainam.metrics import rmse
from xainam.models import NAM

logger: logging.Logger = logging.getLogger(__name__)

NAMES = ("linear", "quadratic", "sine", "zero")
NOISE_STD = 0.1


def main(num_samples: int = 2048, num_steps: int = 300) -> tuple[float, dict[str, float]]:
    r"""Train a NAM on synthetic data and evaluate it on new samples.

    Args:
        num_samples: The number of training samples, also used for the
            test set.
        num_steps: The number of full-batch optimization steps.

    Returns:
        The test RMSE, and the RMSE between the learned and the true
        shape function of each feature, both centered.
    """
    start = time.perf_counter()
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    train_data = make_additive_data(
        num_samples, names=NAMES, noise_std=NOISE_STD, generator=generator
    )
    test_data = make_additive_data(
        num_samples, names=NAMES, noise_std=NOISE_STD, generator=generator
    )

    model = NAM(num_features=len(NAMES), hidden_sizes=(32, 32))
    loss = MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(num_steps):
        optimizer.zero_grad()
        loss(model(train_data.features).prediction, train_data.targets).backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        output = model(test_data.features)
    error = rmse(output.prediction, test_data.targets).item()
    # A shape function is only identified up to a constant, so center both.
    learned = output.contributions - output.contributions.mean(dim=0)
    true = test_data.contributions - test_data.contributions.mean(dim=0)
    shape_errors = {name: rmse(learned[:, i], true[:, i]).item() for i, name in enumerate(NAMES)}

    logger.info("test RMSE: %.4f (noise level: %.2f)", error, NOISE_STD)
    for name, value in shape_errors.items():
        logger.info("shape error of %s: %.4f", name, value)
    logger.info("elapsed time: %.2f s", time.perf_counter() - start)
    return error, shape_errors


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    error, shape_errors = main()
    if error > 1.2 * NOISE_STD or max(shape_errors.values()) > 0.05:
        msg = "the NAM did not learn the shape functions"
        raise SystemExit(msg)
    logger.info("OK: the NAM learned the shape functions")
