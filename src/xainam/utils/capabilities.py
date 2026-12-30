r"""Contain the capabilities that a tool can require from a model.

A capability is a ``typing.Protocol``. A tool checks the one it needs
with ``require_capability``, so it either works on a model or raises a
``TypeError`` that names the model and the missing capability.
"""

from __future__ import annotations

__all__ = [
    "HasGates",
    "HasInverseTransform",
    "HasLinearFeatures",
    "HasMean",
    "HasRoughness",
    "HasTermParameters",
    "HasTerms",
    "HasVariationalLayers",
    "has_capability",
    "require_capability",
]

from typing import TYPE_CHECKING, Any, Protocol, TypeVar, cast, runtime_checkable

from coola.validation import validate_in

if TYPE_CHECKING:
    from collections.abc import Iterator

    import torch
    from torch import nn

T = TypeVar("T")


@runtime_checkable
class HasTerms(Protocol):
    r"""A model that knows its features and its terms.

    Example:
        ```pycon
        >>> from xainam.models import NAM
        >>> from xainam.utils.capabilities import HasTerms, has_capability
        >>> has_capability(NAM(num_features=2), HasTerms)
        True

        ```
    """

    num_features: int
    terms: tuple[tuple[int, ...], ...]


@runtime_checkable
class HasTermParameters(Protocol):
    r"""A model whose terms have their own parameters.

    ``term_parameters`` returns pairs of a parameter and the index of
    the term of each of its rows. A model whose parameters are all
    shared between terms returns an empty list and does not have this
    capability.

    Example:
        ```pycon
        >>> from xainam.models import NAM
        >>> from xainam.utils.capabilities import HasTermParameters, has_capability
        >>> has_capability(NAM(num_features=2), HasTermParameters)
        True

        ```
    """

    def term_parameters(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        r"""Return the parameters of each term."""
        ...


@runtime_checkable
class HasLinearFeatures(Protocol):
    r"""An additive model whose contributions are linear in features of
    the input and in weights, such as ``GPNAM``.

    The contribution of a term is the product of its features, which do
    not depend on any trained parameter, by its weights, and the
    prediction is the bias plus the sum of the contributions.

    Example:
        ```pycon
        >>> from xainam.models import GPNAM
        >>> from xainam.utils.capabilities import HasLinearFeatures, has_capability
        >>> has_capability(GPNAM(num_features=2), HasLinearFeatures)
        True

        ```
    """

    def compute_linear_features(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Return the features of each term, of shape
        ``(batch_size, num_terms, num_basis)``."""
        ...

    def linear_weight(self) -> torch.Tensor:
        r"""Return the weights of the features, of shape
        ``(num_terms, num_basis, num_outputs)``."""
        ...


@runtime_checkable
class HasRoughness(Protocol):
    r"""A module whose shape functions have a roughness, such as
    ``SplineShapeModule``.

    A model has the capability if it is, or contains, such a module:
    check it with ``has_capability``.

    Example:
        ```pycon
        >>> from xainam.models import SplineNAM
        >>> from xainam.utils.capabilities import HasRoughness, has_capability
        >>> has_capability(SplineNAM(num_features=2), HasRoughness)
        True

        ```
    """

    def compute_roughness(self) -> torch.Tensor:
        r"""Return the roughness of each term and output."""
        ...


@runtime_checkable
class HasGates(Protocol):
    r"""A model with a gate per term, such as ``GrandSlamin``.

    Example:
        ```pycon
        >>> from xainam.models import GrandSlamin
        >>> from xainam.utils.capabilities import HasGates, has_capability
        >>> has_capability(GrandSlamin(num_features=2), HasGates)
        True

        ```
    """

    terms: tuple[tuple[int, ...], ...]

    def gates(self) -> torch.Tensor:
        r"""Return the gate of each term."""
        ...


@runtime_checkable
class HasVariationalLayers(Protocol):
    r"""A module that contains layers with a distribution over their
    weights, which have a ``kl_divergence`` method, such as
    ``BayesNAM``.

    Check it with ``has_capability``: the protocol alone does not look
    at the submodules.

    Example:
        ```pycon
        >>> from xainam.models import BayesNAM
        >>> from xainam.utils.capabilities import HasVariationalLayers, has_capability
        >>> has_capability(BayesNAM(num_features=2), HasVariationalLayers)
        True

        ```
    """

    def modules(self) -> Iterator[nn.Module]:
        r"""Return the module and all its submodules."""
        ...


@runtime_checkable
class HasMean(Protocol):
    r"""A loss that knows the mean of the target that the predictions
    describe, such as ``MSELoss``.

    Example:
        ```pycon
        >>> from xainam.losses import MSELoss
        >>> from xainam.utils.capabilities import HasMean, has_capability
        >>> has_capability(MSELoss(), HasMean)
        True

        ```
    """

    def compute_mean(self, prediction: torch.Tensor) -> torch.Tensor:
        r"""Return the means, on the scale of the targets."""
        ...


@runtime_checkable
class HasInverseTransform(Protocol):
    r"""A scaler that maps scaled features back to their original units,
    such as ``MinMaxScaler``.

    Example:
        ```pycon
        >>> from xainam.data import MinMaxScaler
        >>> from xainam.utils.capabilities import HasInverseTransform, has_capability
        >>> has_capability(MinMaxScaler(num_features=2), HasInverseTransform)
        True

        ```
    """

    def inverse_transform(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Return the features in their original units."""
        ...


_REASONS: dict[type, str] = {
    HasInverseTransform: "it has no inverse_transform method",
    HasMean: "it has no compute_mean method",
    HasLinearFeatures: "its contributions are not linear in features and weights",
    HasTerms: "it is not an additive model",
    HasTermParameters: "it has no parameters specific to each term",
    HasRoughness: "it has no module with a compute_roughness method",
    HasGates: "it has no gates method",
    HasVariationalLayers: "it has no variational layer",
}


def has_capability(model: object, capability: type) -> bool:
    r"""Indicate if a model has a capability.

    Args:
        model: The model.
        capability: One of the protocols of this module.

    Returns:
        ``True`` if the model has the capability.

    Raises:
        ValueError: if ``capability`` is not one of the protocols of this
            module.

    Example:
        ```pycon
        >>> from xainam.models import NAM
        >>> from xainam.utils.capabilities import HasRoughness, has_capability
        >>> has_capability(NAM(num_features=2), HasRoughness)
        False

        ```
    """
    validate_in(capability, tuple(_REASONS), name="capability")
    if capability is not HasRoughness and not isinstance(model, capability):
        return False
    additive: Any = model
    if capability is HasRoughness:
        return any(isinstance(module, HasRoughness) for module in _modules(model))
    if capability is HasTermParameters:
        return bool(additive.term_parameters())
    if capability is HasVariationalLayers:
        return any(hasattr(module, "kl_divergence") for module in additive.modules())
    return True


def _modules(model: object) -> list[object]:
    r"""Return a model and, for a ``torch.nn.Module``, its submodules.

    Args:
        model: The model.

    Returns:
        The modules.
    """
    modules = getattr(model, "modules", None)
    return [model] if modules is None else list(modules())


def require_capability(model: object, capability: type[T]) -> T:
    r"""Check that a model has a capability that a tool needs.

    Args:
        model: The model.
        capability: One of the protocols of this module.

    Returns:
        The model, typed with the capability.

    Raises:
        TypeError: if the model does not have the capability.
        ValueError: if ``capability`` is not one of the protocols of this
            module.

    Example:
        ```pycon
        >>> from xainam.models import NAM
        >>> from xainam.utils.capabilities import HasTermParameters, require_capability
        >>> model = require_capability(NAM(num_features=2), HasTermParameters)
        >>> len(model.term_parameters()) > 0
        True

        ```
    """
    if not has_capability(model, capability):
        msg = (
            f"{type(model).__qualname__} does not have the capability {capability.__qualname__}: "
            f"{_REASONS[capability]}"
        )
        raise TypeError(msg)
    return cast("T", model)
