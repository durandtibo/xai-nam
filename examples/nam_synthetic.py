r"""Train a NAM on synthetic data and explain it.

The data are generated from known functions of the features, so the
learned shape curves can be compared with them. It needs the
``lightning`` and ``matplotlib`` extras. Run it with:

python examples/nam_synthetic.py

The figure is saved to ``tmp/results/shape_curves.png`` by default, see
``--output``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import lightning
import torch
from torch.utils.data import DataLoader, TensorDataset

from xainam.data import make_additive_data
from xainam.explain import feature_importance
from xainam.losses import MSELoss
from xainam.metrics import rmse
from xainam.models import NAM
from xainam.penalties import OutputPenalty
from xainam.plot import plot_shape_curves
from xainam.training.lightning import AdditiveLightningModule

logger: logging.Logger = logging.getLogger(__name__)


def train(num_samples: int, max_epochs: int) -> tuple[NAM, torch.Tensor, float]:
    r"""Train a NAM on synthetic data.

    Args:
        num_samples: The number of training samples. The test set has a
            quarter of it.
        max_epochs: The number of epochs.

    Returns:
        The model, the training features and the test RMSE.
    """
    lightning.seed_everything(0, verbose=False)
    generator = torch.Generator().manual_seed(0)
    train_data = make_additive_data(num_samples, generator=generator)
    test_data = make_additive_data(max(num_samples // 4, 1), generator=generator)

    model = NAM(num_features=len(train_data.names), hidden_sizes=(64, 32), activation="exu")
    module = AdditiveLightningModule(
        model,
        loss=MSELoss(),
        penalties=[OutputPenalty(weight=0.001)],
        learning_rate=0.02,
        lr_decay=0.95,
    )
    loader = DataLoader(
        TensorDataset(train_data.features, train_data.targets), batch_size=128, shuffle=True
    )
    trainer = lightning.Trainer(
        max_epochs=max_epochs,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module, loader)

    model.eval()
    with torch.no_grad():
        error = rmse(model(test_data.features).prediction, test_data.targets).item()
    return model, train_data.features, error


def main(args: list[str] | None = None) -> None:
    r"""Train, evaluate and explain a NAM.

    Args:
        args: The command line arguments.
    """
    parser = argparse.ArgumentParser(description="Train a NAM on synthetic data.")
    parser.add_argument("--num-samples", type=int, default=2000)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("tmp/results/shape_curves.png"))
    options = parser.parse_args(args)

    model, features, error = train(options.num_samples, options.max_epochs)
    names = make_additive_data(1).names
    logger.info("test RMSE: %.4f", error)
    for name, value in zip(names, feature_importance(model, features)[:, 0], strict=True):
        logger.info("importance of %s: %.4f", name, value.item())
    options.output.parent.mkdir(parents=True, exist_ok=True)
    plot_shape_curves(model, features, feature_names=names).savefig(options.output)
    logger.info("shape curves saved to %s", options.output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
