r"""Contain the monotonicity penalty of the Monotonic Neural Additive
Models.

Reference: Monotonic Neural Additive Models: Pursuing Regulated Machine
Learning Models for Credit Scoring. Chen D., Ye W. ICAIF 2022. (
https://arxiv.org/pdf/2209.10070)
"""

from __future__ import annotations

__all__ = ["MonotonicityPenalty"]

from typing import TYPE_CHECKING, cast

import torch
from coola.validation import (
    validate_finite,
    validate_ge,
    validate_in,
    validate_int,
    validate_isinstance,
    validate_lt,
)

from xainam.models import AdditiveModel
from xainam.penalties.base import BasePenalty
from xainam.utils.device import supports_float64
from xainam.utils.mode import module_mode
from xainam.utils.validation import validate_index

if TYPE_CHECKING:
    from collections.abc import Mapping

    from torch import nn


class MonotonicityPenalty(BasePenalty):
    r"""Penalize the main effects that are not monotonic in the required
    direction.

    For each constrained feature, the derivative of its main effect is
    computed at ``num_points`` evenly spaced values between the
    ``bounds``. The penalty is the sum over the features and the outputs
    of the mean over these values of ``max(0, -direction * f'(x))**2``.
    The model is evaluated without dropout. The batch is not used.

    The penalty does not guarantee the monotonicity. As in the paper,
    increase ``weight`` and train again until it is zero. It only
    constrains the main effects: the predictions of a model with
    interactions on a constrained feature may not be monotonic.

    Args:
        directions: The direction of each constrained feature: ``1`` for
            a function that must not decrease, ``-1`` for one that must
            not increase.
        weight: The multiplier of the penalty.
        bounds: The range of the values of the features, in the space of
            the model inputs.
        num_points: The number of values of each feature.

    Raises:
        TypeError: if a feature index or ``num_points`` is not an
            integer.
        ValueError: if ``directions`` is empty, if a feature index is
            negative, if a direction is not ``1`` or ``-1``, if
            ``weight`` is not finite or is negative, if ``bounds`` is
            not finite and increasing, or if ``num_points`` is lower
            than 2.
        ValueError: by ``forward``, if a feature index is out of range
            or if a constrained feature has no main effect in the model.
        TypeError: by ``forward``, if the model has no derivative with
            respect to its input, like ``DNAMite``.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> import torch
        >>> from xainam.models import NAM
        >>> from xainam.penalties import MonotonicityPenalty
        >>> from xainam.tasks import Regression
        >>> model = NAM(schema=Schema.numeric(2), task=Regression(), hidden_sizes=(4,))
        >>> penalty = MonotonicityPenalty({0: 1}, weight=10.0)
        >>> bool(penalty(model, model(torch.zeros(3, 2)).contributions) >= 0)
        True

        ```
    """

    def __init__(
        self,
        directions: Mapping[int, int],
        weight: float = 1.0,
        *,
        bounds: tuple[float, float] = (-1.0, 1.0),
        num_points: int = 100,
    ) -> None:
        super().__init__(weight)
        if not directions:
            msg = "Expected at least one constrained feature"
            raise ValueError(msg)
        for feature, direction in directions.items():
            validate_int(feature, name="feature index")
            validate_ge(feature, 0, name="feature index")
            validate_in(direction, (-1, 1), name="direction")
        low, high = bounds
        validate_finite(low, name="bounds")
        validate_finite(high, name="bounds")
        validate_lt(low, high, name="bounds")
        validate_int(num_points, name="num_points")
        validate_ge(num_points, 2, name="num_points")
        self.directions = dict(sorted(directions.items()))
        self.bounds = (float(low), float(high))
        self.num_points = num_points

    def extra_repr(self) -> str:
        return (
            f"{super().extra_repr()}, directions={self.directions}, bounds={self.bounds}, "
            f"num_points={self.num_points}"
        )

    def compute_penalty(self, model: nn.Module, contributions: torch.Tensor) -> torch.Tensor:
        r"""Compute the unweighted penalty.

        Args:
            model: An additive model.
            contributions: The contributions of the model, of shape
                ``(batch_size, num_terms, num_outputs)``.

        Returns:
            The penalty.

        Raises:
            ValueError: if a feature index is out of range.
            TypeError: if a constrained feature has no main effect in the
                model, or if the model has no derivative with respect to
                its input.
        """
        validate_isinstance(model, AdditiveModel, name="model")
        additive = cast("AdditiveModel", model)
        features = list(self.directions)
        for feature in features:
            validate_index(feature, additive.num_features, name="feature index")
        terms = [
            i for i, term in enumerate(additive.terms) if tuple(term) in {(f,) for f in features}
        ]
        missing = set(features) - {additive.terms[i][0] for i in terms}
        if missing:
            msg = (
                f"{type(model).__qualname__} has no main effect for the features {sorted(missing)}"
            )
            raise TypeError(msg)
        signs = contributions.new_tensor(list(self.directions.values()))
        values = torch.linspace(
            *self.bounds,
            self.num_points,
            dtype=contributions.dtype,
            device=contributions.device,
        )
        # A main effect only depends on its own feature, so all the features share one grid.
        # The grid is in scaled units, so the size of a slope does not depend on the raw units.
        grid = values.unsqueeze(-1).repeat(1, additive.num_features).requires_grad_()
        total = contributions.new_zeros(())
        with torch.enable_grad(), module_mode(model):
            model.eval()
            # In float64, on the CPU if needed, so a large offset of the features is kept.
            wide = grid if supports_float64(grid.device) else grid.cpu()
            inputs = additive.scaler.unscale(wide.double())
            outputs = model(inputs).contributions[:, terms]
            for output in range(outputs.shape[-1]):
                (gradient,) = torch.autograd.grad(
                    outputs[..., output].sum(), grid, create_graph=True, allow_unused=True
                )
                if gradient is None:
                    msg = (
                        f"{type(model).__qualname__} has no derivative with respect to its input, "
                        "so its monotonicity cannot be penalized"
                    )
                    raise TypeError(msg)
                violations = torch.relu(-signs * gradient[:, features])
                total = total + violations.square().mean(dim=0).sum()
        return total
