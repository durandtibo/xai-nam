r"""Define utility functions shared by the tests."""

from __future__ import annotations

__all__ = ["make_generator"]

import torch


def make_generator(seed: int = 42) -> torch.Generator:
    r"""Create a seeded CPU random number generator."""
    return torch.Generator().manual_seed(seed)
