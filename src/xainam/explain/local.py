r"""Contain the explanation of given rows."""

from __future__ import annotations

__all__ = ["LocalExplanation", "local_contributions"]

from typing import NamedTuple

import torch
from coola.validation import validate_isinstance

from xainam.models import AdditiveModel
from xainam.utils.validation import validate_feature_shape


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
        prediction: The outputs of the model, on the link scale, of
            shape ``(batch_size, num_outputs)``.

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
    features: torch.Tensor,
    *,
    batch_size: int = 4096,
    missing: torch.Tensor | None = None,
    features_missing: torch.Tensor | None = None,
) -> LocalExplanation:
    r"""Explain the predictions of given rows.

    The contribution of each term is centered on ``features``: it is how
    much the term moves the prediction away from its mean on the data.
    The predictions are the outputs of the model, on the link scale, such
    as logits for a classification, where the model is additive.
    The model is evaluated without dropout.

    Args:
        model: The model.
        input: The rows to explain, of shape
            ``(batch_size, num_features)``.
        features: The reference features, usually those of the training
            data, of shape ``(num_samples, num_features)``.
        batch_size: The number of rows evaluated at once.
        missing: The mask of the missing values of ``input``, of the
            same shape and type ``bool``. ``input`` must be NaN exactly
            where it is ``True``. ``None`` gives no mask.
        features_missing: The mask of the missing values of ``features``, of the
            same shape and type ``bool``. ``features`` must be NaN exactly
            where it is ``True``. ``None`` gives no mask.

    Returns:
        The baseline, which is the mean prediction on ``features``, the
            centered contributions, and the predictions of ``model``.

    Raises:
        TypeError: if the model is not an additive model,
            or if ``batch_size`` is not an integer.
        ValueError: if ``batch_size`` is lower than 1,
            or if ``input`` or ``features`` does not have the shape
            ``(num_samples, num_features)``, or if ``features`` has no
            sample.
        ValueError: if a mask does not match its features (see
            ``validate_features``), or is given to a model that does
            not handle the missing values.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> import torch
        >>> from xainam.explain import local_contributions
        >>> from xainam.models import NAM
        >>> from xainam.tasks import Regression
        >>> data = torch.rand(20, 3, generator=torch.Generator().manual_seed(0))
        >>> output = local_contributions(NAM(schema=Schema.numeric(3), task=Regression()), data[:2], data)
        >>> output.contributions.shape
        torch.Size([2, 3, 1])
        >>> torch.allclose(output.prediction, output.baseline + output.contributions.sum(dim=1))
        True

        ```
    """
    validate_isinstance(model, AdditiveModel, name="model")
    validate_feature_shape(input, model.num_features)
    validate_feature_shape(features, model.num_features, min_samples=1)
    means = model.compute_mean_contributions(
        features, batch_size=batch_size, missing=features_missing
    )
    values = model.compute_contributions(input, batch_size=batch_size, missing=missing)
    means = means.to(values.device)
    prediction = model.compute_outputs(input, batch_size=batch_size, missing=missing)
    intercept = model.intercept.detach().to(values.device)
    baseline = (intercept + means.sum(dim=0)).to(prediction.dtype)
    return LocalExplanation(baseline, (values - means).to(values.dtype), prediction)
