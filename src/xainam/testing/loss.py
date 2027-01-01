r"""Contain functions to check if the loss of a module decreases."""

from __future__ import annotations

__all__ = ["is_loss_decreasing", "is_loss_decreasing_with_adam", "is_loss_decreasing_with_sgd"]


import logging
from typing import TYPE_CHECKING

from coola.random import random_seed as torch_seed
from coola.validation import validate_finite, validate_gt, validate_int
from torch.nn.utils import clip_grad_norm_
from torch.optim import SGD, Adam, Optimizer

from xainam.models import AdditiveOutput
from xainam.utils.mode import module_mode
from xainam.utils.validation import validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor
    from torch.nn import Module

logger: logging.Logger = logging.getLogger(__name__)


def _compute_loss(
    module: Module,
    criterion: Module | Callable[[Tensor, Tensor], Tensor],
    features: Tensor,
    target: Tensor,
) -> Tensor:
    r"""Compute the loss of the output of a module.

    Args:
        module: The module. It returns a tensor or an
            ``AdditiveOutput``.
        criterion: The criterion.
        features: The input of the module.
        target: The target used to compute the loss.

    Returns:
        The loss. For an ``AdditiveOutput``, the criterion is applied to
            its ``outputs``.
    """
    output = module(features)
    if isinstance(output, AdditiveOutput):
        output = output.outputs
    return criterion(output, target)


def is_loss_decreasing(
    module: Module,
    criterion: Module | Callable[[Tensor, Tensor], Tensor],
    optimizer: Optimizer,
    features: Tensor,
    target: Tensor,
    *,
    n_iterations: int = 1,
    random_seed: int = 1548783767065776748,
    max_norm: float | None = 1.0,
) -> bool:
    r"""Check if the loss decreased after some iterations.

    The loss is evaluated in eval mode. With batch normalization, the
    running statistics lag behind the weights during the first steps, so
    use enough iterations (for example 100).

    Args:
        module: The module to test. It must have a single input
            tensor, and return a tensor or an ``AdditiveOutput``, whose
            ``outputs`` are then used.
        criterion: The criterion to test.
        optimizer: The optimizer to update the weights of the model.
        features: The input of the module.
        target: The target used to compute the loss.
        n_iterations: The number of optimization steps.
        random_seed: The random seed to make the function
            deterministic if the module contains randomness. It is
            applied to the two evaluations of the loss and to the
            optimization steps.
        max_norm: The maximum norm used to clip the gradients before
            each optimization step. ``None`` disables the clipping.

    Returns:
        ``True`` if the loss decreased after some iterations,
            otherwise ``False``.

    Raises:
        TypeError: If ``n_iterations`` or ``random_seed`` is not an
            integer, or ``max_norm`` is not a number.
        ValueError: If ``n_iterations`` is lower than 1, or if
            ``max_norm`` is not ``None`` and not finite and strictly
            positive.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> import torch
        >>> from torch import nn
        >>> from torch.optim import SGD
        >>> from xainam.testing import is_loss_decreasing
        >>> module = nn.Linear(4, 2)
        >>> is_loss_decreasing(
        ...     module=module,
        ...     criterion=nn.MSELoss(),
        ...     optimizer=SGD(module.parameters(), lr=0.01),
        ...     features=torch.rand(4, 4),
        ...     target=torch.rand(4, 2),
        ... )
        True
        >>> from xainam.models import NAM
        >>> from xainam.tasks import Regression
        >>> _ = torch.manual_seed(0)
        >>> model = NAM(schema=Schema.numeric(4), task=Regression(), hidden_sizes=(8,))
        >>> is_loss_decreasing(
        ...     module=model,
        ...     criterion=nn.MSELoss(),
        ...     optimizer=SGD(model.parameters(), lr=0.01),
        ...     features=torch.rand(4, 4),
        ...     target=torch.rand(4, 1),
        ... )
        True

        ```
    """
    validate_positive_int(n_iterations, name="n_iterations")
    validate_int(random_seed, name="random_seed")
    if max_norm is not None:
        validate_finite(max_norm, name="max_norm")
        validate_gt(max_norm, 0, name="max_norm")
    with module_mode(module):
        module.eval()
        with torch_seed(random_seed):
            initial_loss = _compute_loss(module, criterion, features, target).item()
        logger.debug("Initial loss value: %s", initial_loss)

        module.train()
        with torch_seed(random_seed):
            for _ in range(n_iterations):
                optimizer.zero_grad()
                loss = _compute_loss(module, criterion, features, target)
                loss.backward()
                if max_norm is not None:
                    clip_grad_norm_(module.parameters(), max_norm=max_norm, norm_type=2)
                optimizer.step()

        module.eval()
        with torch_seed(random_seed):
            final_loss = _compute_loss(module, criterion, features, target).item()
        logger.debug("Final loss value: %s", final_loss)
    return final_loss < initial_loss


def is_loss_decreasing_with_adam(
    module: Module,
    criterion: Module | Callable[[Tensor, Tensor], Tensor],
    features: Tensor,
    target: Tensor,
    *,
    lr: float = 0.0003,
    n_iterations: int = 1,
    random_seed: int = 1548783767065776748,
    max_norm: float | None = 1.0,
) -> bool:
    r"""Check if the loss decreased after some iterations.

    The module is trained with the Adam optimizer.

    Args:
        module: The module to test. It must have a single input
            tensor, and return a tensor or an ``AdditiveOutput``, whose
            ``outputs`` are then used.
        criterion: The criterion to test.
        features: The input of the module.
        target: The target used to compute the loss.
        lr: The learning rate.
        n_iterations: The number of optimization steps.
        random_seed: The random seed to make the function
            deterministic if the module contains randomness. It is
            applied to the two evaluations of the loss and to the
            optimization steps.
        max_norm: The maximum norm used to clip the gradients before
            each optimization step. ``None`` disables the clipping.

    Returns:
        ``True`` if the loss decreased after some iterations,
            otherwise ``False``.

    Raises:
        TypeError: If ``lr`` or ``max_norm`` is not a number, or if
            ``n_iterations`` or ``random_seed`` is not an integer.
        ValueError: If ``lr`` is not finite and strictly positive, if
            ``n_iterations`` is lower than 1, or if ``max_norm`` is not
            ``None`` and not finite and strictly positive.

    Example:
        ```pycon
        >>> import torch
        >>> from torch import nn
        >>> from xainam.testing import is_loss_decreasing_with_adam
        >>> is_loss_decreasing_with_adam(
        ...     module=nn.Linear(4, 2),
        ...     criterion=nn.MSELoss(),
        ...     features=torch.rand(4, 4),
        ...     target=torch.rand(4, 2),
        ...     lr=0.0003,
        ... )
        True

        ```
    """
    validate_finite(lr, name="lr")
    validate_gt(lr, 0, name="lr")
    return is_loss_decreasing(
        module=module,
        criterion=criterion,
        optimizer=Adam(module.parameters(), lr=lr),
        features=features,
        target=target,
        n_iterations=n_iterations,
        random_seed=random_seed,
        max_norm=max_norm,
    )


def is_loss_decreasing_with_sgd(
    module: Module,
    criterion: Module | Callable[[Tensor, Tensor], Tensor],
    features: Tensor,
    target: Tensor,
    *,
    lr: float = 0.01,
    n_iterations: int = 1,
    random_seed: int = 1548783767065776748,
    max_norm: float | None = 1.0,
) -> bool:
    r"""Check if the loss decreased after some iterations.

    The module is trained with the ``torch.optim.SGD`` optimizer.

    Args:
        module: The module to test. It must have a single input
            tensor, and return a tensor or an ``AdditiveOutput``, whose
            ``outputs`` are then used.
        criterion: The criterion to test.
        features: The input of the module.
        target: The target used to compute the loss.
        lr: The learning rate.
        n_iterations: The number of optimization steps.
        random_seed: The random seed to make the function
            deterministic if the module contains randomness. It is
            applied to the two evaluations of the loss and to the
            optimization steps.
        max_norm: The maximum norm used to clip the gradients before
            each optimization step. ``None`` disables the clipping.

    Returns:
        ``True`` if the loss decreased after some iterations,
            otherwise ``False``.

    Raises:
        TypeError: If ``lr`` or ``max_norm`` is not a number, or if
            ``n_iterations`` or ``random_seed`` is not an integer.
        ValueError: If ``lr`` is not finite and strictly positive, if
            ``n_iterations`` is lower than 1, or if ``max_norm`` is not
            ``None`` and not finite and strictly positive.

    Example:
        ```pycon
        >>> import torch
        >>> from torch import nn
        >>> from xainam.testing import is_loss_decreasing_with_sgd
        >>> is_loss_decreasing_with_sgd(
        ...     module=nn.Linear(4, 2),
        ...     criterion=nn.MSELoss(),
        ...     features=torch.rand(4, 4),
        ...     target=torch.rand(4, 2),
        ...     lr=0.01,
        ... )
        True

        ```
    """
    validate_finite(lr, name="lr")
    validate_gt(lr, 0, name="lr")
    return is_loss_decreasing(
        module=module,
        criterion=criterion,
        optimizer=SGD(module.parameters(), lr=lr),
        features=features,
        target=target,
        n_iterations=n_iterations,
        random_seed=random_seed,
        max_norm=max_norm,
    )
