r"""Contain the base class of the shape modules."""

from __future__ import annotations

__all__ = ["BaseShapeModule"]

import copy
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Self

import torch
from torch import nn

from xainam.utils.parameters import collect_structural_parameters
from xainam.utils.validation import validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Mapping


class BaseShapeModule(nn.Module, ABC):
    r"""Define the base class of the shape modules.

    A shape module computes one function per term of an additive model.
    It maps the values of the features of the terms to their
    contributions. A module with ``handles_missing`` set to ``True``
    computes a contribution for the missing values (NaN) itself.

    Args:
        num_terms: The number of terms.
        in_features: The number of features of each term (its order).
        out_features: The number of outputs of each term.

    Raises:
        TypeError: if ``num_terms``, ``in_features`` or
            ``out_features`` is not an integer.
        ValueError: if ``num_terms``, ``in_features`` or
            ``out_features`` is lower than 1.

    Shape:
        - Input: ``(batch_size, num_terms, in_features)``.
        - Output: ``(batch_size, num_terms, out_features)``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.shapes import MLPShapeModule
        >>> module = MLPShapeModule(3, 1, 1, hidden_sizes=(4,))
        >>> module.num_terms, module.in_features, module.out_features
        (3, 1, 1)

        ```
    """

    handles_missing: bool = False

    def __init__(self, num_terms: int, in_features: int, out_features: int) -> None:
        super().__init__()
        validate_positive_int(num_terms, name="num_terms")
        validate_positive_int(in_features, name="in_features")
        validate_positive_int(out_features, name="out_features")
        self.num_terms = num_terms
        self.in_features = in_features
        self.out_features = out_features

    @abstractmethod
    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Compute the contributions of the terms.

        Args:
            input: The values of the features of the terms, of shape
                ``(batch_size, num_terms, in_features)``.

        Returns:
            The contributions, of shape
                ``(batch_size, num_terms, out_features)``.
        """

    def weights(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        r"""Return the weights specific to each term, parameters whose
        value zero switches the term off, with the term of each of their
        rows.

        The base class returns every parameter, except the structural
        ones declared by the module and its submodules, with one row per
        term. A module whose weights are not all of this kind, or have
        several rows per term, overrides it.

        Returns:
            Pairs of a parameter and the index of the term of each of its
                rows (first dimension).

        Example:
            ```pycon
            >>> from xainam.shapes import MLPShapeModule
            >>> parameter, terms = MLPShapeModule(2, 1, 1, hidden_sizes=(4,)).weights()[0]
            >>> terms
            tensor([0, 1])

            ```
        """
        structural = {id(parameter) for parameter in collect_structural_parameters(self)}
        terms = torch.arange(self.num_terms)
        return [
            (parameter, terms.to(parameter.device))
            for parameter in self.parameters()
            if id(parameter) not in structural
        ]

    def roughness(self) -> torch.Tensor:
        r"""Compute the roughness of the function of each term and output.

        Returns:
            The roughness, of shape ``(num_terms, out_features)``. The
                base class returns zeros: only some modules, such as
                ``SplineShapeModule``, have one.

        Example:
            ```pycon
            >>> from xainam.shapes import MLPShapeModule
            >>> MLPShapeModule(2, 1, 1, hidden_sizes=(4,)).roughness()
            tensor([[0.],
                    [0.]])

            ```
        """
        return torch.zeros((self.num_terms, self.out_features))

    def config(self) -> dict[str, Any]:
        r"""Return the arguments that rebuild the module, without its
        parameters and buffers, which are in its ``state_dict``.

        A module with other constructor arguments than the base class
        adds them.

        Returns:
            The arguments, as JSON types.

        Example:
            ```pycon
            >>> from xainam.shapes import TensorProductShapeModule
            >>> config = TensorProductShapeModule(3, 2, 1, num_bases=4, num_reference=8).config()
            >>> config["num_terms"], config["in_features"], config["num_bases"]
            (3, 2, 4)

            ```
        """
        return {
            "num_terms": self.num_terms,
            "in_features": self.in_features,
            "out_features": self.out_features,
        }

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        r"""Build a module from the arguments returned by ``config``.

        Args:
            config: The arguments.

        Returns:
            The new module.
        """
        return cls(**config)

    def initialize(
        self,
        input: torch.Tensor,  # noqa: A002
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        r"""Set what depends on the data, such as bins or knots, before
        training.

        The base class does nothing.

        Args:
            input: The values of the features of the terms, of shape
                ``(num_samples, num_terms, in_features)``.
            generator: The random number generator, for the modules that
                draw from the data.
        """

    def select(self, index: torch.Tensor) -> BaseShapeModule | None:
        r"""Build a module that computes some of the terms only.

        Args:
            index: The indices of the terms to keep, in their new order,
                a tensor of type ``long``.

        Returns:
            A new module, which shares nothing with this one, or ``None``
                if the parameters of the terms cannot be separated. The
                base class returns ``None``.
        """

    def _copy_with_num_terms(self, num_terms: int) -> Self:
        r"""Copy the module and set the number of terms of the copy,
        whose tensors the caller then slices.

        Args:
            num_terms: The number of terms of the copy.

        Returns:
            The copy.
        """
        module = copy.deepcopy(self)
        module.num_terms = num_terms
        return module
