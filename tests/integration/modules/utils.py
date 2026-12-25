r"""Define the helpers of the contract tests."""

from __future__ import annotations

__all__ = ["flatten_output"]

from typing import Any

import torch


def flatten_output(output: Any) -> tuple[torch.Tensor, ...]:
    r"""Return the tensors of the output of a module as a tuple."""
    return (output,) if isinstance(output, torch.Tensor) else tuple(output)
