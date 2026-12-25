from __future__ import annotations

import logging

import torch

import xainam
from xainam.models import NAM

logger: logging.Logger = logging.getLogger(__name__)


def check_version() -> None:
    logger.info("Checking __version__...")
    assert xainam.__version__ != "0.0.0+unknown"


def check_models() -> None:
    logger.info("Checking 'models' package...")
    output = NAM(num_features=3)(torch.zeros(2, 3))
    assert output.prediction.shape == (2, 1)


def main() -> None:
    check_version()
    check_models()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
