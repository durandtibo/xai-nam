r"""Define the helpers of the contract tests."""

from __future__ import annotations

__all__ = ["disable_randomness", "flatten_output"]

from typing import Any

import torch
from torch import nn

from xainam.nn import TermDropout, VariationalGroupedLinear


def flatten_output(output: Any) -> tuple[torch.Tensor, ...]:
    r"""Return the tensors of the output of a module as a tuple."""
    return (output,) if isinstance(output, torch.Tensor) else tuple(output)


def disable_randomness(module: nn.Module) -> nn.Module:
    r"""Switch off the dropouts and the sampling noise of a module, in
    place, and return it."""
    for submodule in module.modules():
        if isinstance(submodule, nn.Dropout | TermDropout):
            submodule.p = 0.0
        if isinstance(submodule, nn.MultiheadAttention):
            submodule.dropout = 0.0
        for name in ("last_dropout", "attention_dropout", "ff_dropout"):
            if isinstance(getattr(submodule, name, None), float):
                setattr(submodule, name, 0.0)
        if isinstance(submodule, VariationalGroupedLinear):
            # The standard deviation is ``softplus(rho)``, which is zero for a very negative value.
            with torch.no_grad():
                submodule.weight_rho.fill_(-100.0)
                if submodule.bias_rho is not None:
                    submodule.bias_rho.fill_(-100.0)
    return module
