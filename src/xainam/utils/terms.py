r"""Contain functions to work with the parameters of the terms of an
additive model."""

from __future__ import annotations

__all__ = ["get_term_parameters"]

from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from torch import nn


def get_term_parameters(model: nn.Module) -> list[tuple[torch.Tensor, torch.Tensor]]:
    r"""Return the parameters of each term, including its contribution
    for missing values.

    Args:
        model: A model with a ``term_parameters`` method.

    Returns:
        Pairs of a parameter and the index of the term of each of its
            rows.

    Raises:
        NotImplementedError: if the model has no parameter specific to
            each term.

    Example:
        ```pycon
        >>> from xainam.models import NAM
        >>> from xainam.utils.terms import get_term_parameters
        >>> parameter, terms = get_term_parameters(NAM(num_features=2, hidden_sizes=(4,)))[0]
        >>> terms
        tensor([0, 1])

        ```
    """
    additive: Any = model
    groups = list(additive.term_parameters())
    missing = getattr(model, "missing_values", None)
    if missing is not None:
        groups.append((missing, torch.arange(len(missing), device=missing.device)))
    return groups
