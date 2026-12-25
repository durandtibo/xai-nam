r"""Contain functions shared by the explanation tools."""

from __future__ import annotations

__all__ = ["check_explainable"]

from typing import TYPE_CHECKING

from xainam.utils.validation import validate_input_shape

if TYPE_CHECKING:
    import torch

    from xainam.models import BaseAdditiveModel
    from xainam.training import Ensemble


def check_explainable(model: BaseAdditiveModel | Ensemble, data: torch.Tensor) -> None:
    r"""Check that a model can be explained on some data.

    Args:
        model: The model.
        data: The features.

    Raises:
        RuntimeError: if the model is not centered.
        ValueError: if ``data`` does not have the shape
            ``(num_samples, num_features)`` or has no sample.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.explain.utils import check_explainable
        >>> from xainam.models import NAM
        >>> model = NAM(num_features=2)
        >>> model.center(torch.zeros(4, 2))
        >>> check_explainable(model, torch.zeros(4, 2))

        ```
    """
    if not model.is_centered:
        msg = "The model is not centered: call model.center(train_data) before explaining it"
        raise RuntimeError(msg)
    validate_input_shape(data, (model.num_features,))
    if data.ndim != 2 or data.shape[0] == 0:
        msg = (
            f"Expected data of shape (num_samples >= 1, {model.num_features}) "
            f"but received {tuple(data.shape)}"
        )
        raise ValueError(msg)
