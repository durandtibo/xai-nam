r"""Check that the installed ``xainam`` package works.

The script is run by the CI against a package that is *installed* (built
from the source distribution or the wheel, or downloaded from PyPI), not
against the source tree. It is a standalone script, not a pytest module:
it must run in an environment where only ``xainam`` (and the requested
extras) are installed, so it does not import ``pytest`` or an optional
library at module level.

Usage::

    python tests/package/checks.py                     # no extra
    python tests/package/checks.py --extra matplotlib  # matplotlib is required
    python tests/package/checks.py --extra all         # every extra is required
"""

from __future__ import annotations

import argparse
import importlib
import logging
from typing import TYPE_CHECKING

import torch

import xainam
from xainam.data import Schema
from xainam.models import NAM
from xainam.tasks import Regression

if TYPE_CHECKING:
    from collections.abc import Sequence

logger: logging.Logger = logging.getLogger(__name__)

# Extra name -> modules that the extra installs.
EXTRA_MODULES = {
    "datasets": ("polars",),
    "matplotlib": ("matplotlib",),
}


def check_version() -> None:
    r"""Check that the installed package has a version."""
    logger.info("Checking __version__...")
    assert xainam.__version__ != "0.0.0+unknown"


def check_models() -> None:
    r"""Check a forward pass of a model."""
    logger.info("Checking 'models' package...")
    output = NAM(schema=Schema.numeric(3), task=Regression())(torch.zeros(2, 3))
    assert output.outputs.shape == (2, 1)


def check_extra(extra: str) -> None:
    r"""Check that the libraries of an extra can be imported.

    Args:
        extra: The name of the extra, ``"all"`` for every extra, or an
            empty string for none.
    """
    if not extra:
        return
    names = list(EXTRA_MODULES) if extra == "all" else [extra]
    for name in names:
        logger.info("Checking the '%s' extra...", name)
        for module in EXTRA_MODULES[name]:
            importlib.import_module(module)


def main(args: Sequence[str] | None = None) -> None:
    r"""Run the checks.

    Args:
        args: The command line arguments, ``sys.argv[1:]`` by default.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra", default="", choices=["", "all", *EXTRA_MODULES])
    options = parser.parse_args(args)
    check_version()
    check_models()
    check_extra(options.extra)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
