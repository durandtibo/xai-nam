r"""Train a small NAM in a few seconds and check that it works.

The data are generated from known functions of the features, so the test
error can be compared with the noise level and each learned shape
function with the true one. The script exits with an error if the model
did not learn them. It only needs ``torch`` and runs on the CPU:

python examples/nam_quickstart.py
"""

from __future__ import annotations

import time

import torch
from rich import get_console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich.text import Text

from xainam.data import TabularData, split_data
from xainam.data.synthetic import make_additive_data
from xainam.losses import MSELoss
from xainam.metrics import rmse
from xainam.models import NAM

NAMES = ("linear", "quadratic", "sine", "zero")
NOISE_STD = 0.1
SEED = 0
LEARNING_RATE = 0.02
MAX_ERROR = 1.2 * NOISE_STD
MAX_SHAPE_ERROR = 0.05


def make_results_table(error: float, shape_errors: dict[str, float]) -> Table:
    r"""Compare the errors of the model with their thresholds.

    Args:
        error: The test RMSE.
        shape_errors: The RMSE of the shape function of each feature.

    Returns:
        A table with a row per error: its value, the largest accepted
            value and whether it passes.
    """
    table = Table()
    table.add_column("check")
    table.add_column("RMSE", justify="right")
    table.add_column("max", justify="right")
    table.add_column("result")
    rows = [("test predictions", error, MAX_ERROR)]
    rows += [(f"shape of {name}", value, MAX_SHAPE_ERROR) for name, value in shape_errors.items()]
    for check, value, maximum in rows:
        result = "[green]✓ pass[/]" if value <= maximum else "[bold red]✗ fail[/]"
        table.add_row(check, f"{value:.4f}", f"{maximum:.2f}", result)
    return table


def train(
    model: NAM,
    loss: MSELoss,
    train_data: TabularData,
    val_data: TabularData,
    num_steps: int,
) -> None:
    r"""Train the model with full-batch Adam and show the progress.

    Args:
        model: The model, updated in place.
        loss: The loss to minimize.
        train_data: The data to train on.
        val_data: The data of the validation loss.
        num_steps: The number of optimization steps.
    """
    console = get_console()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    console.print(Text(f"Loss: {loss}"))
    console.print(f"Optimizer: Adam (learning rate {LEARNING_RATE:g}), full batch")
    console.print(
        f"torch {torch.__version__}, {torch.get_num_threads()} threads, seed {SEED}", style="dim"
    )
    log_every = max(num_steps // 10, 1)
    progress = Progress(
        TextColumn("Step"),
        MofNCompleteColumn(),
        BarColumn(),
        TimeElapsedColumn(),
        console=console,
    )
    train_start = time.perf_counter()
    with progress:
        task = progress.add_task("training", total=num_steps)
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
                progress.console.print(
                    f"step {step:>{len(str(num_steps))}}/{num_steps}: "
                    f"training loss {value.item():.4f}, validation loss {val_value.item():.4f}"
                )
            progress.advance(task)
    console.print(f"Training time: {time.perf_counter() - train_start:.2f} s")


def main(num_samples: int = 5000, num_steps: int = 500) -> tuple[float, dict[str, float]]:
    r"""Train a NAM on synthetic data and evaluate it on new samples.

    Args:
        num_samples: The total number of samples, split into training
            (70%), validation (10%) and test (the rest) sets.
        num_steps: The number of full-batch optimization steps.

    Returns:
        The test RMSE, and the RMSE between the learned and the true
        shape function of each feature, both centered.
    """
    start = time.perf_counter()
    console = get_console()
    torch.manual_seed(SEED)
    generator = torch.Generator().manual_seed(SEED)

    console.rule("[bold]1. Data")
    data = make_additive_data(num_samples, names=NAMES, noise_std=NOISE_STD, generator=generator)
    num_train, num_val = int(0.7 * num_samples), int(0.1 * num_samples)
    train_data, val_data, test_data = split_data(
        data, [num_train, num_val, num_samples - num_train - num_val]
    )
    console.print(f"Target: a sum of known functions of {len(NAMES)} features ({', '.join(NAMES)})")
    console.print(Text(data.summary()))
    console.print(f"Noise level: {NOISE_STD:.2f}, the best test RMSE one can expect")
    console.print(
        f"Samples: {len(train_data.features):,} train, {len(val_data.features):,} validation, "
        f"{len(test_data.features):,} test"
    )

    model = NAM(num_features=len(NAMES), hidden_sizes=(32, 32))
    loss = MSELoss()

    console.rule("[bold]2. Model")
    num_parameters = sum(p.numel() for p in model.parameters())
    console.print(Text(f"Model:\n{model}"))
    console.print(f"Number of parameters: {num_parameters:,}")

    console.rule("[bold]3. Training")
    # ``fit`` does it on its own: a loop of your own calls it, to fit the scaling of the model.
    model.initialize(train_data.features)
    train(model, loss, train_data, val_data, num_steps)

    model.eval()
    with torch.no_grad():
        output = model(test_data.features)
    error = rmse(output.prediction, test_data.targets).item()
    # A shape function is only identified up to a constant, so center both.
    learned = output.contributions - output.contributions.mean(dim=0)
    if test_data.contributions is None:
        msg = "The data have no ground truth contributions"
        raise RuntimeError(msg)
    true = test_data.contributions - test_data.contributions.mean(dim=0)
    shape_errors = {name: rmse(learned[:, i], true[:, i]).item() for i, name in enumerate(NAMES)}

    console.rule("[bold]4. Results on the test set")
    console.print(make_results_table(error, shape_errors))
    console.print(f"Total time: {time.perf_counter() - start:.2f} s", style="dim")
    return error, shape_errors


if __name__ == "__main__":
    error, shape_errors = main()
    if error > MAX_ERROR or max(shape_errors.values()) > MAX_SHAPE_ERROR:
        msg = "✗ The NAM did not learn the shape functions"
        raise SystemExit(msg)
    get_console().print("[bold green]✓ The NAM learned the shape functions")
