r"""Contain the group lasso penalty of the Sparse Neural Additive Models.

Reference: Sparse Neural Additive Model: Interpretable Deep Learning
with Feature Selection via Group Sparsity. Xu S. et al. 2022. (
https://arxiv.org/pdf/2202.12482)
"""

from __future__ import annotations

__all__ = ["GroupLassoPenalty"]

from typing import TYPE_CHECKING, cast

import torch
from coola.validation import validate_ge, validate_in, validate_isinstance

from xainam.models import AdditiveModel
from xainam.penalties.base import BasePenalty
from xainam.utils.capabilities import HasTermParameters, require_capability

if TYPE_CHECKING:
    from torch import nn

_METHODS = ("subgradient", "proximal")


class GroupLassoPenalty(BasePenalty):
    r"""Penalize the sum over the terms of the Euclidean norm of the
    parameters of each term, which switches whole terms off.

    With a ``NAM``, it is the Sparse Neural Additive Model. The group of
    a term is made of the parameters that only this term uses, given by
    ``model.term_parameters()``; the parameters shared by terms, such as
    a basis, and the bias of the model are not penalized. Frozen
    parameters are ignored.

    With ``method='subgradient'``, the penalty is differentiated like
    any loss: the parameters of a useless term get close to zero but are
    rarely exactly zero. With ``method='proximal'``, the penalty has no
    gradient and ``proximal_step`` must be called after each optimizer
    step: a term whose norm is below ``step_size * weight`` becomes
    exactly zero. ``fit`` calls it. With Adam, the
    learning rate is only an approximation of the step size: Adam takes
    much larger steps than ``step_size * gradient``, so ``weight``
    usually has to be large, for example around 1.

    Args:
        weight: The multiplier of the penalty.
        method: ``'subgradient'`` or ``'proximal'``.

    Raises:
        ValueError: if ``weight`` is not finite or is negative, or if
            ``method`` is unknown.
        TypeError: by ``forward``, and by ``proximal_step``
            with ``method='proximal'``, if the model has no parameters
            specific to each term, as ``SPAM``, ``HONAM``, ``NATT`` and
            ``NODEGAM``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import NAM
        >>> from xainam.penalties import GroupLassoPenalty
        >>> from xainam.tasks import Regression
        >>> model = NAM(num_features=3, task=Regression(), hidden_sizes=(4,))
        >>> penalty = GroupLassoPenalty(weight=100.0, method="proximal")
        >>> penalty.proximal_step(model, step_size=1.0)
        >>> bool((model(torch.ones(2, 3)).contributions == 0).all())
        True

        ```
    """

    def __init__(self, weight: float = 1.0, *, method: str = "subgradient") -> None:
        super().__init__(weight)
        validate_in(method, _METHODS, name="method")
        self.method = method

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, method={self.method!r}"

    def compute_penalty(self, model: nn.Module, contributions: torch.Tensor) -> torch.Tensor:
        r"""Compute the unweighted penalty.

        Args:
            model: A model with a ``term_parameters`` method.
            contributions: The contributions of the model, of shape
                ``(batch_size, num_terms, num_outputs)``.

        Returns:
            The sum of the norms of the terms, without gradient if
                ``method`` is ``'proximal'``.

        Raises:
            TypeError: if the model has no parameter specific
                to each term.
        """
        squares = _term_squared_norms(model, contributions.shape[1])
        # The gradient of the square root is infinite at zero; the subgradient used there is zero.
        positive = squares > 0
        norms = torch.where(positive, torch.where(positive, squares, 1.0).sqrt(), 0.0)
        total = norms.sum()
        return total.detach() if self.method == "proximal" else total

    @torch.no_grad()
    def proximal_step(self, model: nn.Module, step_size: float) -> None:
        r"""Shrink the parameters of each term towards zero, if
        ``method`` is ``'proximal'``.

        The parameters ``x`` of a term become
        ``x * max(0, 1 - step_size * weight / norm(x))``. It does
        nothing if ``method`` is ``'subgradient'``.

        Args:
            model: The model, changed in place.
            step_size: The step size of the optimizer.

        Raises:
            ValueError: if ``step_size`` is negative.
            TypeError: if ``method`` is ``'proximal'`` and the
                model has no parameter specific to each term.
        """
        validate_ge(step_size, 0.0, name="step_size")
        if self.method != "proximal":
            return
        additive = require_capability(model, HasTermParameters)
        validate_isinstance(model, AdditiveModel, name="model")
        num_terms = len(cast("AdditiveModel", model).terms)
        norms = _term_squared_norms(model, num_terms).sqrt()
        threshold = step_size * self.weight
        tiny = torch.finfo(norms.dtype).tiny
        scales = (1.0 - threshold / norms.clamp(min=tiny)).clamp(min=0.0)
        for parameter, index in additive.term_parameters():
            if parameter.requires_grad:
                shape = (-1,) + (1,) * (parameter.ndim - 1)
                parameter.mul_(scales[index].reshape(shape))


def _term_squared_norms(model: nn.Module, num_terms: int) -> torch.Tensor:
    r"""Compute the squared Euclidean norm of the trainable parameters of
    each term.

    Args:
        model: A model with a ``term_parameters`` method.
        num_terms: The number of terms of the model.

    Returns:
        The squared norms, of shape ``(num_terms,)``.

    Raises:
        TypeError: if the model has no parameter specific to
            each term.
    """
    additive = require_capability(model, HasTermParameters)
    groups = [(p, index) for p, index in additive.term_parameters() if p.requires_grad]
    if not groups:
        return torch.zeros(num_terms)
    squares = groups[0][0].new_zeros(num_terms)
    for parameter, index in groups:
        squares = squares.index_add(
            0, index, parameter.square().reshape(len(parameter), -1).sum(dim=1)
        )
    return squares
