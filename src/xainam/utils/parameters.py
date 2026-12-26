r"""Contain helpers on the parameters of the modules.

A parameter is either a *weight*, whose value zero switches a term off,
or a *structural* parameter, such as an intercept, a knot, a location, a
scale, a threshold or a gate. A module declares its structural
parameters with a ``structural_parameters`` method, so the penalties do
not act on them.
"""

from __future__ import annotations

__all__ = ["HasStructuralParameters", "collect_structural_parameters"]

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from torch import nn


@runtime_checkable
class HasStructuralParameters(Protocol):
    r"""A module that has parameters which are not weights.

    ``structural_parameters`` returns the module's own ones: the ones of
    its submodules are declared by the submodules.

    Example:
        ```pycon
        >>> from xainam.models import NAM
        >>> from xainam.utils.parameters import HasStructuralParameters
        >>> isinstance(NAM(num_features=2), HasStructuralParameters)
        True

        ```
    """

    def structural_parameters(self) -> list[nn.Parameter]:
        r"""Return the parameters of the module that are not weights."""
        ...


def collect_structural_parameters(module: nn.Module) -> list[nn.Parameter]:
    r"""Collect the structural parameters of a module and of its
    submodules.

    Args:
        module: The module.

    Returns:
        The parameters declared by the ``structural_parameters`` method
            of the module and of its submodules, each one once.

    Example:
        ```pycon
        >>> from xainam.shapes import SplineShapeModule
        >>> from xainam.utils.parameters import collect_structural_parameters
        >>> module = SplineShapeModule(2, 1, num_knots=5)
        >>> [parameter.shape for parameter in collect_structural_parameters(module)]
        [torch.Size([2, 5])]

        ```
    """
    parameters = {
        id(parameter): parameter
        for submodule in module.modules()
        if isinstance(submodule, HasStructuralParameters)
        for parameter in submodule.structural_parameters()
    }
    return list(parameters.values())
