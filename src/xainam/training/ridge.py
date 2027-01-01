r"""Contain the closed-form ridge regression of the models that are linear
in their weights."""

from __future__ import annotations

__all__ = ["fit_ridge"]

import math
from typing import TYPE_CHECKING, cast

import torch
from coola.validation import validate_finite, validate_gt, validate_isinstance

from xainam.models import GPNAM
from xainam.tasks import Regression
from xainam.utils.device import move_to_device
from xainam.utils.missing import validate_features
from xainam.utils.validation import validate_feature_shape, validate_target_shape

if TYPE_CHECKING:
    from xainam.models import AdditiveModel


@torch.no_grad()
def fit_ridge(
    model: AdditiveModel,
    features: torch.Tensor,
    target: torch.Tensor,
    *,
    missing: torch.Tensor | None = None,
    regularization: float = 1.0,
) -> None:
    r"""Set the bias and the weights of a model to the ridge regression
    solution of a regression with the squared error.

    The model must be a ``GPNAM``, whose contributions are linear in
    its weights. It solves
    ``(regularization D + P^T P) w = P^T target``, with a QR
    decomposition of ``P`` augmented with
    ``sqrt(regularization) D``, where the rows of ``P`` are ``1``
    followed by the features of all the terms of a sample, and ``D`` is
    the identity with ``0`` for the bias. The bias is not regularized,
    so adding a constant to the target adds it to the predictions. It is
    the posterior mean under a flat prior on the bias, a standard normal
    prior on the weights and a noise of variance ``regularization``.
    Equation 8 of the GP-NAM paper also regularizes the bias. Only the active terms are fitted: the inactive
    ones keep their weights and their constant contribution.

    For a model with ``missing_values=True``, the contribution of a term
    with a missing value is its missing value: the features of the term
    are zero on these rows, and ``P`` has one more column per term, which
    marks them. The missing values are fitted and regularized with the
    weights, so they are zero for a term without missing values.

    The features are in their raw units. A model that is not
    ``initialized`` is initialized on them first, which fits its
    scaling.

    It computes on the CPU, in the dtype of the features of the model and
    of ``target`` promoted to at least ``float32``.

    Note:
        In ``float32``, the solution can be inaccurate when the
        regularization is very small and the features are collinear. Use a
        ``float64`` model for more precision.

    Args:
        model: The model. It is modified.
        features: The features of the training data, of shape
            ``(num_samples, num_features)``, on any device, with NaN at
            the missing values.
        target: The targets, of shape ``(num_samples, num_outputs)``.
        missing: The mask of the missing values, of the shape of
            ``features`` and type ``bool``, where ``True`` means missing.
            ``None`` marks no value.
        regularization: The strength of the ridge penalty.

    Raises:
        TypeError: if the model is not a ``GPNAM``, or if its task is not
            ``Regression``.
        ValueError: if ``features``, ``target`` or ``missing`` do not have
            the expected shapes, if there is no sample, if a target is NaN
            or infinite, if ``features`` is infinite or not NaN exactly
            where ``missing`` marks a value, if ``missing`` is given and the model has no missing values, or if
            ``regularization`` is not finite and strictly positive.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> import torch
        >>> from xainam.models import GPNAM
        >>> from xainam.tasks import Regression
        >>> from xainam.training import fit_ridge
        >>> model = GPNAM(
        ...     schema=Schema.numeric(3), task=Regression(), num_frequencies=20, missing_values=True
        ... )
        >>> data = torch.rand(100, 3, generator=torch.Generator().manual_seed(0))
        >>> target = data.sum(dim=1, keepdim=True)
        >>> missing = data < 0.1
        >>> data = data.masked_fill(missing, torch.nan)
        >>> fit_ridge(model, data, target, missing=missing)
        >>> model(data, missing=missing).outputs.shape
        torch.Size([100, 1])

        ```
    """
    validate_isinstance(model, GPNAM, name="model")
    linear = cast("GPNAM", model)
    validate_finite(regularization, name="regularization")
    validate_gt(regularization, 0.0, name="regularization")
    validate_feature_shape(features, model.num_features, min_samples=1)
    validate_features(features, missing)
    validate_target_shape(target, (features.shape[0], model.num_outputs))
    validate_isinstance(model.task, Regression, name="model.task")
    model.task.validate_target(target)
    if missing is not None and model.missing_values is None:
        raise model._missing_values_error()

    if not model.initialized:
        model.initialize(features, missing=missing)
    values = move_to_device(features, model)
    if missing is None:
        mask = torch.zeros_like(values, dtype=torch.bool)
    else:
        mask = missing.to(values.device)
    term_missing = torch.stack([mask[:, list(term)].any(dim=1) for term in model.terms], dim=1)
    basis = linear.compute_linear_features(torch.where(mask, 0.0, values))
    term_missing = term_missing.to(basis.device)
    basis = basis * ~term_missing.unsqueeze(-1)
    active = model.active.nonzero().flatten()
    dtype = torch.promote_types(torch.promote_types(basis.dtype, target.dtype), torch.float32)
    columns = [basis[:, active].flatten(1).cpu().to(dtype)]
    columns.insert(0, columns[0].new_ones((len(values), 1)))
    # The positions, in ``missing_values``, of the values of the active terms.
    fitted = None
    if model.missing_values is not None:
        fitted = model.active[model.replaced_terms].nonzero().flatten()
        columns.append(term_missing[:, model.replaced_terms[fitted]].cpu().to(dtype))
    design = torch.cat(columns, dim=1)

    # The normal equations would square the condition number of the design: solve the least
    # squares problem of the augmented design instead.
    # The first column, of the bias, has no penalty row.
    penalty = math.sqrt(regularization) * torch.eye(design.shape[1], dtype=dtype)[1:]
    # The inactive terms add their constants to every prediction.
    constant = model.constants[~model.active].sum(dim=0)
    residual = target.detach().cpu().to(dtype) - constant.cpu().to(dtype)
    residual = torch.cat([residual, residual.new_zeros((len(penalty), residual.shape[1]))])
    q, r = torch.linalg.qr(torch.cat([design, penalty]))
    solution = torch.linalg.solve_triangular(r, q.T @ residual, upper=True)

    model.bias.copy_(solution[0])
    weight = linear.linear_weight()
    end = 1 + len(active) * weight.shape[1]
    weight[active] = solution[1:end].reshape(len(active), *weight.shape[1:]).to(weight)
    if fitted is not None and model.missing_values is not None:
        model.missing_values[fitted] = solution[end:].to(model.missing_values)
