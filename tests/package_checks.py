from __future__ import annotations

import logging

import xainam

logger: logging.Logger = logging.getLogger(__name__)


def check_version() -> None:
    logger.info("Checking __version__...")
    assert xainam.__version__ != "0.0.0+unknown"


def main() -> None:
    check_version()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
