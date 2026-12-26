r"""Contain the explanation of given rows."""

from __future__ import annotations

__all__ = ["local_contributions"]

from typing import TYPE_CHECKING

import torch

from xainam.models import AdditiveOutput
from xainam.utils.contributions import compute_contributions_in_batches, compute_mean_contributions
from xainam.utils.mode import module_mode
from xainam.utils.validation import validate_features

if TYPE_CHECKING:
    from xainam.models import AdditiveModel


@torch.no_grad()
def local_contributions(
    model: AdditiveModel,
    input: torch.Tensor,  # noqa: A002
    data: torch.Tensor,
    *,
    batch_size: int = 4096,
) -> AdditiveOutput:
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

    Returns:
        The predictions of ``model``, and the centered contributions.
            The prediction is the sum of the centered contributions plus
            the mean prediction on ``data``.

    Raises:
        TypeError: if ``batch_size`` is not an integer.
        ValueError: if ``batch_size`` is lower than 1,
            or if ``input`` or ``data`` does not have the shape
            ``(num_samples, num_features)``, or if ``data`` has no
            sample.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.explain import local_contributions
        >>> from xainam.models import NAM
        >>> data = torch.rand(20, 3, generator=torch.Generator().manual_seed(0))
        >>> output = local_contributions(NAM(num_features=3), data[:2], data)
        >>> output.contributions.shape
        torch.Size([2, 3, 1])

        ```
    """
    validate_features(input, model.num_features)
    validate_features(data, model.num_features, min_samples=1)
    means = compute_mean_contributions(model, data, batch_size=batch_size)
    values = compute_contributions_in_batches(model, input, batch_size=batch_size)
    with module_mode(model):
        model.eval()
        prediction = model.intercept + values.sum(dim=1)
    return AdditiveOutput(prediction, (values - means).to(values.dtype))
