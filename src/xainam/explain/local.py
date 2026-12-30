r"""Contain the explanation of given rows."""

from __future__ import annotations

__all__ = ["LocalExplanation", "local_contributions"]

from typing import TYPE_CHECKING, NamedTuple

import torch

from xainam.utils.capabilities import HasTerms, require_capability
from xainam.utils.contributions import compute_contributions_in_batches, compute_mean_contributions
from xainam.utils.mode import module_mode
from xainam.utils.validation import validate_feature_shape

if TYPE_CHECKING:
    from xainam.models import AdditiveModel


class LocalExplanation(NamedTuple):
    r"""Contain the explanation of given rows relative to reference data.

    The prediction is the baseline plus the sum of the contributions over
    the terms: ``prediction == baseline + contributions.sum(dim=1)``.

    Attributes:
        baseline: The mean prediction on the reference data, of shape
            ``(num_outputs,)``.
        contributions: The contribution of each term, centered on the
            reference data, of shape
            ``(batch_size, num_terms, num_outputs)``.
        prediction: The predictions of the model, of shape
            ``(batch_size, num_outputs)``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.explain import LocalExplanation
        >>> explanation = LocalExplanation(
        ...     baseline=torch.ones(1),
        ...     contributions=torch.zeros(2, 3, 1),
        ...     prediction=torch.ones(2, 1),
        ... )
        >>> explanation.baseline
        tensor([1.])

        ```
    """

    baseline: torch.Tensor
    contributions: torch.Tensor
    prediction: torch.Tensor


@torch.no_grad()
def local_contributions(
    model: AdditiveModel,
    input: torch.Tensor,  # noqa: A002
    data: torch.Tensor,
    *,
    batch_size: int = 4096,
    missing: torch.Tensor | None = None,
    data_missing: torch.Tensor | None = None,
) -> LocalExplanation:
    r"""Explain the predictions of given rows.

    The contribution of each term is centered on ``data``: it is how
    much the term moves the prediction away from its mean on the data.
    The model is evaluated without dropout.

    Args:
        model: The model.
        input: The rows to explain, of shape
            ``(batch_size, num_features)``.
        data: The reference features, usually those of the training
            data, of shape ``(num_samples, num_features)``.
        batch_size: The number of rows evaluated at once.
        missing: The mask of the missing values of ``input``, of the
            same shape and type ``bool``. ``input`` must be NaN exactly
            where it is ``True``. ``None`` gives no mask.
        data_missing: The mask of the missing values of ``data``, of the
            same shape and type ``bool``. ``data`` must be NaN exactly
            where it is ``True``. ``None`` gives no mask.

    Returns:
        The baseline, which is the mean prediction on ``data``, the
            centered contributions, and the predictions of ``model``.

    Raises:
        TypeError: if the model is not an additive model,
            or if ``batch_size`` is not an integer.
        ValueError: if ``batch_size`` is lower than 1,
            or if ``input`` or ``data`` does not have the shape
            ``(num_samples, num_features)``, or if ``data`` has no
            sample.
        ValueError: if a mask does not match its features (see
            ``validate_features``), or is given to a model that does
            not handle the missing values.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.explain import local_contributions
        >>> from xainam.models import NAM
        >>> data = torch.rand(20, 3, generator=torch.Generator().manual_seed(0))
        >>> output = local_contributions(NAM(num_features=3), data[:2], data)
        >>> output.contributions.shape
        torch.Size([2, 3, 1])
        >>> torch.allclose(output.prediction, output.baseline + output.contributions.sum(dim=1))
        True

        ```
    """
    require_capability(model, HasTerms)
    validate_feature_shape(input, model.num_features)
    validate_feature_shape(data, model.num_features, min_samples=1)
    means = compute_mean_contributions(model, data, batch_size=batch_size, missing=data_missing)
    values = compute_contributions_in_batches(model, input, batch_size=batch_size, missing=missing)
    means = means.to(values.device)
    with module_mode(model):
        model.eval()
        intercept = model.intercept.to(values.device)
        prediction = intercept + values.sum(dim=1)
    baseline = (intercept + means.sum(dim=0)).to(prediction.dtype)
    return LocalExplanation(baseline, (values - means).to(values.dtype), prediction)
