r"""Contain helpers on the parameters of the modules.

A parameter is either a *weight*, whose value zero switches a term off,
or a *structural* parameter, such as an intercept, a knot, a location, a
scale, a threshold or a gate. A module declares its structural
parameters with a ``structural_parameters`` method, so the penalties do
not act on them. The scales and shifts of the ``torch`` normalization
layers are structural too.
"""

from __future__ import annotations

__all__ = ["HasStructuralParameters", "collect_structural_parameters"]

from typing import Protocol, runtime_checkable

from torch import nn

_NORMALIZATION_LAYERS = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.SyncBatchNorm,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
    nn.GroupNorm,
    nn.LayerNorm,
)


@runtime_checkable
class HasStructuralParameters(Protocol):
    r"""A module that has parameters which are not weights.

    ``structural_parameters`` returns the module's own ones: the ones of
    its submodules are declared by the submodules.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> from xainam.models import NAM
        >>> from xainam.utils.parameters import HasStructuralParameters
        >>> from xainam.tasks import Regression
        >>> isinstance(NAM(schema=Schema.numeric(2), task=Regression()), HasStructuralParameters)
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
            of the module and of its submodules, and those of the
            normalization layers of ``torch`` (batch, instance, group and
            layer normalization), each one once.

    Example:
        ```pycon
        >>> from xainam.shapes import SplineShapeModule
        >>> from xainam.utils.parameters import collect_structural_parameters
        >>> module = SplineShapeModule(2, 1, num_knots=5)
        >>> [parameter.shape for parameter in collect_structural_parameters(module)]
        [torch.Size([2, 5])]

        ```
    """
    parameters = {}
    for submodule in module.modules():
        if isinstance(submodule, HasStructuralParameters):
            parameters.update({id(p): p for p in submodule.structural_parameters()})
        if isinstance(submodule, _NORMALIZATION_LAYERS):
            parameters.update({id(p): p for p in submodule.parameters(recurse=False)})
    return list(parameters.values())
