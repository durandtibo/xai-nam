r"""Contain the Neural Additive Model (NAM).

Reference: Neural Additive Models: Interpretable Machine Learning with
Neural Nets. Agarwal R., Melnick L., Frosst N., Zhang X., Lengerich B.,
Caruana R., Hinton G. NeurIPS 2021. (
https://arxiv.org/pdf/2004.13912)
"""

from __future__ import annotations

__all__ = ["NAM"]

from typing import TYPE_CHECKING

from xainam.models.base import BaseAdditiveModel
from xainam.shapes import MLPShapeModule
from xainam.utils.validation import validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch


class NAM(BaseAdditiveModel):
    r"""Implement the Neural Additive Model, with one subnetwork per
    feature.

    The inputs are expected to be preprocessed, usually scaled to
    ``[-1, 1]`` as in the paper.

    Args:
        num_features: The number of input features.
        num_outputs: The number of outputs.
        hidden_sizes: The number of units of each hidden layer of the
            subnetworks.
        activation: The type of the first hidden layer: ``'relu'`` or
            ``'exu'``.
        dropout: The dropout probability inside the subnetworks.
        feature_dropout: The probability to drop a whole subnetwork
            during training.

    Raises:
        TypeError: if a size is not an integer.
        ValueError: if a size is lower than 1, if ``activation`` is not
            ``'relu'`` or ``'exu'``, if ``activation`` is ``'exu'`` and
            ``hidden_sizes`` is empty, or if ``dropout`` or
            ``feature_dropout`` is not in ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import NAM
        >>> model = NAM(num_features=8, hidden_sizes=(16, 8), activation="exu")
        >>> output = model(torch.zeros(5, 8))
        >>> output.prediction.shape
        torch.Size([5, 1])
        >>> output.contributions.shape
        torch.Size([5, 8, 1])

        ```
    """

    def __init__(
        self,
        num_features: int,
        num_outputs: int = 1,
        *,
        hidden_sizes: Sequence[int] = (64, 64, 32),
        activation: str = "relu",
        dropout: float = 0.0,
        feature_dropout: float = 0.0,
    ) -> None:
        validate_positive_int(num_features, name="num_features")
        super().__init__(
            num_features,
            [(i,) for i in range(num_features)],
            num_outputs,
            feature_dropout=feature_dropout,
        )
        self.shape_module: MLPShapeModule = MLPShapeModule(
            num_features,
            1,
            num_outputs,
            hidden_sizes=hidden_sizes,
            activation=activation,
            dropout=dropout,
        )

    def compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return self.shape_module(input.unsqueeze(-1))
