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
from coola.display.rich import configure_rich_logging

from xainam.data import make_additive_data, split_data
from xainam.losses import MSELoss
from xainam.metrics import rmse
from xainam.models import NAM

logger: logging.Logger = logging.getLogger(__name__)

NAMES = ("linear", "quadratic", "sine", "zero")
NOISE_STD = 0.1
SEED = 0
LEARNING_RATE = 0.02


def main(num_samples: int = 5000, num_steps: int = 500) -> tuple[float, dict[str, float]]:
    r"""Train a NAM on synthetic data and evaluate it on new samples.

    Args:
        num_samples: The total number of samples, split into training
            (80%), validation (10%) and test (the rest) sets.
        num_steps: The number of full-batch optimization steps.

    Returns:
        The test RMSE, and the RMSE between the learned and the true
        shape function of each feature, both centered.
    """
    start = time.perf_counter()
    torch.manual_seed(SEED)
    generator = torch.Generator().manual_seed(SEED)
    logger.info(
        "torch %s with %d threads, seed: %d", torch.__version__, torch.get_num_threads(), SEED
    )
    data = make_additive_data(num_samples, names=NAMES, noise_std=NOISE_STD, generator=generator)
    num_train, num_val = int(0.7 * num_samples), int(0.1 * num_samples)
    train_data, val_data, test_data = split_data(
        data, [num_train, num_val, num_samples - num_train - num_val]
    )

    logger.info("data (noise level: %.2f):\n%s", NOISE_STD, data.summary())
    logger.info(
        "number of samples: %d train, %d validation, %d test",
        len(train_data.features),
        len(val_data.features),
        len(test_data.features),
    )

    model = NAM(num_features=len(NAMES), hidden_sizes=(32, 32))
    loss = MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    logger.info("model:\n%s", model)
    logger.info("number of parameters: %d", sum(p.numel() for p in model.parameters()))
    logger.info("loss: %s", loss)
    logger.info("optimizer: Adam (learning rate: %g)", LEARNING_RATE)

    logger.info("training for %d full-batch steps", num_steps)
    log_every = max(num_steps // 10, 1)
    train_start = time.perf_counter()
    for step in range(1, num_steps + 1):
        model.train()
        optimizer.zero_grad()
        value = loss(model(train_data.features).prediction, train_data.targets)
        value.backward()
        optimizer.step()
        if step == 1 or step % log_every == 0 or step == num_steps:
            model.eval()
            with torch.no_grad():
                val_value = loss(model(val_data.features).prediction, val_data.targets)
            logger.info(
                "step %d/%d: training loss: %.4f, validation loss: %.4f",
                step,
                num_steps,
                value.item(),
                val_value.item(),
            )
    logger.info("training time: %.2f s", time.perf_counter() - train_start)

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
    logger.info("total time: %.2f s", time.perf_counter() - start)
    return error, shape_errors


if __name__ == "__main__":
    configure_rich_logging(level=logging.INFO)
    error, shape_errors = main()
    max_error, max_shape_error = 1.2 * NOISE_STD, 0.05
    logger.info("thresholds: test RMSE <= %.2f, shape errors <= %.2f", max_error, max_shape_error)
    if error > max_error or max(shape_errors.values()) > max_shape_error:
        msg = "the NAM did not learn the shape functions"
        raise SystemExit(msg)
    logger.info("OK: the NAM learned the shape functions")
