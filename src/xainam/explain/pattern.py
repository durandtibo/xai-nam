r"""Contain PatternGAM, which corrects the importance that additive
models give to suppressor variables.

Reference: Correcting misinterpretations of additive models. Clark B.,
Wilming R., Schulz H., Zhumagambetov R., Panknin D., Haufe S. NeurIPS
2025. (
https://proceedings.neurips.cc/paper_files/paper/2025/hash/31888563b194f9bb33ce1aebc7e1551c-Abstract-Conference.html)
"""

from __future__ import annotations

__all__ = ["PatternGAM", "pattern_gam"]

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_gt, validate_isinstance
from torch.nn import functional

from xainam.data import validate_table_data
from xainam.models import AdditiveModel
from xainam.tasks import Binary, Regression
from xainam.utils.validation import (
    validate_feature_shape,
    validate_single_output,
)

if TYPE_CHECKING:
    from xainam.data import TableData


@dataclass(frozen=True)
class PatternGAM:
    r"""Define the PatternGAM explanation of a fitted additive model.

    All the attributes have the shape ``(num_terms,)``, in the order of
    ``model.terms``.

    Attributes:
        pattern: The activation pattern: the regression coefficient of
            each standardized contribution on the prediction.
        slope: The slope ``b`` of the univariate model
            ``b f(x) + d`` of the target fitted on each term.
        intercept: The intercept ``d`` of that model.
        model_std: The standard deviation of the contribution of each
            term of the model.
        pattern_std: The standard deviation of ``b f(x) + d``: how much
            the term is associated with the target.

    Example:
        ```pycon
        >>> from xainam.data import Schema, TableData
        >>> import torch
        >>> from xainam.explain import pattern_gam
        >>> from xainam.models import NAM
        >>> from xainam.tasks import Regression
        >>> model = NAM(schema=Schema.numeric(3), task=Regression()).eval()
        >>> x = torch.rand(20, 3, generator=torch.Generator().manual_seed(0))
        >>> explanation = pattern_gam(model, TableData(model.schema, x, x[:, :1]))
        >>> explanation.pattern.shape, explanation.importance.shape
        (torch.Size([3]), torch.Size([3]))

        ```
    """

    pattern: torch.Tensor
    slope: torch.Tensor
    intercept: torch.Tensor
    model_std: torch.Tensor
    pattern_std: torch.Tensor

    @property
    def importance(self) -> torch.Tensor:
        r"""The product of ``model_std`` and ``pattern_std``, large for
        the terms that are both used by the model and associated with
        the target."""
        return self.model_std * self.pattern_std

    def transform(self, contributions: torch.Tensor) -> torch.Tensor:
        r"""Compute the PatternGAM shape functions from contributions of
        the model.

        Args:
            contributions: The contributions of the model, centered on the
                data of ``pattern_gam``, for example from
                ``local_contributions``, of shape
                ``(batch_size, num_terms, 1)``.

        Returns:
            ``slope * contributions + intercept``, with the shape of the
                input.

        Raises:
            ValueError: if ``contributions`` does not have the shape
                ``(batch_size, num_terms, 1)``.
        """
        if contributions.ndim != 3 or contributions.shape[1:] != (len(self.slope), 1):
            msg = (
                f"Expected contributions of shape (batch_size, {len(self.slope)}, 1) "
                f"but received {tuple(contributions.shape)}"
            )
            raise ValueError(msg)
        return contributions * self.slope.unsqueeze(-1) + self.intercept.unsqueeze(-1)


@torch.no_grad()
def pattern_gam(
    model: AdditiveModel,
    data: TableData,
    *,
    batch_size: int = 4096,
) -> PatternGAM:
    r"""Explain a fitted additive model with PatternGAM.

    A suppressor is a feature without association with the target, which
    a model uses to cancel the noise of another feature, so its shape
    function is not zero. PatternGAM measures the association instead:
    the coefficient of each term on the prediction (activation pattern),
    and a univariate model of the target fitted on each term, linear for
    a regression and logistic for a classification. The task of the
    model says which of the two it is.

    The weight of a row, if the data have weights, is its weight in all
    the means and regressions, as if the row were repeated.

    The contributions are centered on ``data``, and ``slope`` and
    ``intercept`` refer to the centered contributions. The terms that are
    constant on the data have a zero pattern and slope.

    The statistics are computed on the device of the data, in the dtype
    of the contributions promoted to at least ``float32``.

    Args:
        model: A model with one output, whose task is ``Regression`` or
            ``Binary``.
        data: The data, usually the training data, with the schema of
            the model and targets of shape ``(num_samples, 1)``, ``0`` or
            ``1`` for a classification.
        batch_size: The number of rows evaluated at once.

    Returns:
        The explanation.

    Raises:
        TypeError: if the model is not an additive model, if ``data`` is
            not a ``TableData``, if ``batch_size`` is not an integer, if
            the model does not have one output, or if the task of the
            model is not one of the supported tasks.
        ValueError: if ``batch_size`` is lower than 1, if ``data`` does
            not have the schema of the model, has no row or no target, has
            only zero weights, or if a target is not valid for the task.

    Example:
        ```pycon
        >>> from xainam.data import Schema, TableData
        >>> import torch
        >>> from xainam.explain import pattern_gam
        >>> from xainam.models import NAM
        >>> from xainam.tasks import Binary
        >>> model = NAM(schema=Schema.numeric(2), task=Binary()).eval()
        >>> x = torch.rand(20, 2, generator=torch.Generator().manual_seed(0))
        >>> data = TableData(model.schema, x, (x[:, :1] > 0.5).float())
        >>> pattern_gam(model, data).slope.shape
        torch.Size([2])

        ```
    """
    validate_isinstance(model, AdditiveModel, name="model")
    validate_isinstance(model.task, (Regression, Binary), name="model.task")
    validate_table_data(data, model.schema)
    validate_feature_shape(data.features, model.num_features, min_samples=1)
    validate_single_output(model.num_outputs, name=type(model).__qualname__)
    target = data.require_target()
    if target.shape != (len(data), 1):
        msg = f"Expected targets of shape ({len(data)}, 1) but received {tuple(target.shape)}"
        raise ValueError(msg)
    model.task.validate_target(target)
    contributions = model.compute_contributions(data, batch_size=batch_size)
    output = model.compute_outputs(data, batch_size=batch_size)
    working_dtype = torch.promote_types(contributions.dtype, torch.float32)
    values = contributions[..., 0].to(working_dtype)
    # The share of each row in the means.
    share = values.new_ones(len(data)) if data.weight is None else data.weight.to(values)
    validate_gt(share.sum().item(), 0.0, name="sum of the weights")
    share = share / share.sum()
    values = values - share @ values
    prediction = output[:, 0].to(working_dtype)
    target = target[:, 0].to(values)
    model_std = (share @ values.square()).sqrt()
    used = model_std > 0
    scale = torch.where(used, model_std, 1.0)
    mean = share @ values
    standardized = torch.where(used, (values - mean) / scale, 0.0)
    centered = prediction - share @ prediction
    variance = share @ centered.square()
    pattern = (
        (standardized * share[:, None]).T @ centered / torch.where(variance > 0, variance, 1.0)
    )
    if isinstance(model.task, Regression):
        slope = (standardized * share[:, None]).T @ (target - share @ target)
        intercept = (share @ target).expand_as(slope)
    else:
        slope, intercept = _fit_logistic(standardized, target, share)
    # The models are fitted on the standardized terms: go back to the scale of the contributions.
    slope = torch.where(used, slope / scale, 0.0)
    intercept = intercept - slope * mean
    dtype = contributions.dtype
    return PatternGAM(
        pattern=pattern.to(dtype),
        slope=slope.to(dtype),
        intercept=intercept.to(dtype),
        model_std=model_std.to(dtype),
        pattern_std=(slope.abs() * model_std).to(dtype),
    )


def _fit_logistic(
    features: torch.Tensor, target: torch.Tensor, share: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Fit one univariate logistic regression per column.

    Args:
        features: The standardized values, of shape
            ``(num_samples, num_terms)``.
        target: The classes, ``0`` or ``1``, of shape
            ``(num_samples,)``.
        share: The share of each sample in the mean loss, of shape
            ``(num_samples,)``, which sums to 1.

    Returns:
        The slopes and the intercepts, each of shape ``(num_terms,)``.
    """
    weights = features.new_zeros((2, features.shape[1]), requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [weights], max_iter=100, tolerance_grad=1e-9, line_search_fn="strong_wolfe"
    )
    expanded = target.unsqueeze(1).expand_as(features)

    def closure() -> torch.Tensor:
        r"""Compute the loss of all the regressions and its gradient.

        Returns:
            The sum over the regressions of their mean losses.
        """
        optimizer.zero_grad()
        logits = features * weights[0] + weights[1]
        # The regressions are independent: their mean losses are summed.
        loss = functional.binary_cross_entropy_with_logits(logits, expanded, reduction="none")
        loss = (share @ loss).sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        optimizer.step(closure)
    return weights[0].detach(), weights[1].detach()
