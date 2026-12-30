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
from coola.validation import validate_in
from torch.nn import functional

from xainam.losses import BCEWithLogitsLoss, MSELoss
from xainam.utils.capabilities import HasTerms, require_capability
from xainam.utils.contributions import compute_contributions_in_batches
from xainam.utils.mode import module_mode
from xainam.utils.validation import validate_feature_shape

if TYPE_CHECKING:
    from xainam.models import AdditiveModel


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
        >>> import torch
        >>> from xainam.explain import pattern_gam
        >>> from xainam.models import NAM
        >>> model = NAM(num_features=3).eval()
        >>> data = torch.rand(20, 3, generator=torch.Generator().manual_seed(0))
        >>> explanation = pattern_gam(model, data, data[:, :1])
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
    data: torch.Tensor,
    targets: torch.Tensor,
    *,
    task: str = "regression",
    batch_size: int = 4096,
    missing: torch.Tensor | None = None,
) -> PatternGAM:
    r"""Explain a fitted additive model with PatternGAM.

    A suppressor is a feature without association with the target, which
    a model uses to cancel the noise of another feature, so its shape
    function is not zero. PatternGAM measures the association instead:
    the coefficient of each term on the prediction (activation pattern),
    and a univariate model of the target fitted on each term, linear for
    a regression and logistic for a classification.

    The contributions are centered on ``data``, and ``slope`` and
    ``intercept`` refer to the centered contributions. The terms that are
    constant on the data have a zero pattern and slope.

    The statistics are computed on the device of the data, in the dtype
    of the contributions promoted to at least ``float32``.

    Args:
        model: A model with one output.
        data: The features, usually those of the training data, of
            shape ``(num_samples, num_features)``.
        targets: The targets, of shape ``(num_samples, 1)``, ``0`` or
            ``1`` for a classification.
        task: ``'regression'`` or ``'classification'``.
        batch_size: The number of rows evaluated at once.
        missing: The mask of the missing values of ``data``, of the
            same shape and type ``bool``. ``data`` must be NaN exactly
            where it is ``True``. ``None`` gives no mask.

    Returns:
        The explanation.

    Raises:
        TypeError: if the model is not an additive model,
            or if ``batch_size`` is not an integer,
            or if the model does not have one output.
        ValueError: if ``batch_size`` is lower than 1,
            or if ``task`` is invalid, or if ``data`` or
            ``targets`` do not have the expected shapes.
        ValueError: if a mask does not match its features (see
            ``validate_features``), or is given to a model that does
            not handle the missing values.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.explain import pattern_gam
        >>> from xainam.models import NAM
        >>> model = NAM(num_features=2).eval()
        >>> data = torch.rand(20, 2, generator=torch.Generator().manual_seed(0))
        >>> targets = (data[:, :1] > 0.5).float()
        >>> pattern_gam(model, data, targets, task="classification").slope.shape
        torch.Size([2])

        ```
    """
    require_capability(model, HasTerms)
    validate_in(task, ("regression", "classification"), name="task")
    validate_feature_shape(data, model.num_features, min_samples=1)
    if model.num_outputs != 1:
        msg = (
            f"{type(model).__qualname__} has {model.num_outputs} outputs: PatternGAM needs a model "
            "with one output"
        )
        raise TypeError(msg)
    if targets.shape != (data.shape[0], 1):
        msg = f"Expected targets of shape ({data.shape[0]}, 1) but received {tuple(targets.shape)}"
        raise ValueError(msg)
    loss = MSELoss() if task == "regression" else BCEWithLogitsLoss()
    loss.validate_target(targets)
    contributions = compute_contributions_in_batches(
        model, data, batch_size=batch_size, missing=missing
    )
    with module_mode(model):
        model.eval()
        output = model.intercept.to(contributions.device) + contributions.sum(dim=1)
    working_dtype = torch.promote_types(contributions.dtype, torch.float32)
    values = contributions[..., 0].to(working_dtype)
    values = values - values.mean(dim=0)
    prediction = output[:, 0].to(working_dtype)
    targets = targets[:, 0].to(values)
    model_std = values.std(dim=0, correction=0)
    used = model_std > 0
    scale = torch.where(used, model_std, 1.0)
    mean = values.mean(dim=0)
    standardized = torch.where(used, (values - mean) / scale, 0.0)
    centered = prediction - prediction.mean()
    variance = centered.square().mean()
    pattern = standardized.T @ centered / len(data) / torch.where(variance > 0, variance, 1.0)
    if task == "regression":
        slope = standardized.T @ (targets - targets.mean()) / len(data)
        intercept = targets.mean().expand_as(slope)
    else:
        slope, intercept = _fit_logistic(standardized, targets)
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
    features: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Fit one univariate logistic regression per column.

    Args:
        features: The standardized values, of shape
            ``(num_samples, num_terms)``.
        targets: The classes, ``0`` or ``1``, of shape
            ``(num_samples,)``.

    Returns:
        The slopes and the intercepts, each of shape ``(num_terms,)``.
    """
    weights = features.new_zeros((2, features.shape[1]), requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [weights], max_iter=100, tolerance_grad=1e-9, line_search_fn="strong_wolfe"
    )
    expanded = targets.unsqueeze(1).expand_as(features)

    def closure() -> torch.Tensor:
        r"""Compute the loss of all the regressions and its gradient.

        Returns:
            The sum over the regressions of their mean losses.
        """
        optimizer.zero_grad()
        logits = features * weights[0] + weights[1]
        # The regressions are independent: their mean losses are summed.
        loss = functional.binary_cross_entropy_with_logits(logits, expanded, reduction="sum")
        loss = loss / len(targets)
        loss.backward()
        return loss

    with torch.enable_grad():
        optimizer.step(closure)
    return weights[0].detach(), weights[1].detach()
