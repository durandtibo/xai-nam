r"""Contain the Evidential Neural Additive Model.

Reference: EviNAM: Intelligibility and Uncertainty via Evidential Neural
Additive Models. Schleibaum S., Thielmann A., Teusch J., Säfken B.,
Müller J. P. 2026. (
https://arxiv.org/pdf/2601.08556)
"""

from __future__ import annotations

__all__ = ["EviNAM"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_ge, validate_int
from torch.nn import functional

from xainam.models.nam import NAM
from xainam.utils.state import check_state_buffer

if TYPE_CHECKING:
    from collections.abc import Sequence


class EviNAM(NAM):
    r"""Implement the Evidential Neural Additive Model, which predicts
    the parameters of a prior over the distribution of the target.

    For a regression, the four outputs are the parameters ``gamma``,
    ``nu``, ``alpha`` and ``beta`` of a Normal-Inverse-Gamma
    distribution, to train with ``EvidentialRegressionLoss``. For a
    classification, the outputs are the parameters ``alpha`` of a
    Dirichlet distribution, one per class, to train with
    ``EvidentialClassificationLoss``.

    The activation of each parameter is applied to each term before the
    terms are added, as in the paper, so every parameter is a sum of
    contributions that can be plotted: ``gamma`` is not transformed, and
    the others are positive thanks to ``softplus``. The intercept goes
    through the same activation. ``1`` is added once to ``alpha``, as in
    the evidential models, and not once per term, which would make its
    lower bound grow with the number of features.

    ``intercept`` is the intercept of the model: the activated ``bias``,
    plus ``1`` for ``alpha``.

    The ``state_dict`` stores the number of classes, so it only loads
    into a model with the same one: a regression and a classification of
    4 classes have outputs of the same shape.

    Args:
        num_features: The number of input features.
        num_classes: ``None`` for a regression of one target, otherwise
            the number of classes of a classification.
        pairs: The pairs of features that have an interaction term,
            after the main effects: ``'all'`` or a list of pairs of
            indices.
        hidden_sizes: The number of units of each hidden layer of the
            subnetworks.
        activation: The type of the first hidden layer: ``'relu'`` or
            ``'exu'``.
        dropout: The dropout probability inside the subnetworks.
        feature_dropout: The probability to drop a whole subnetwork
            during training.
        missing_values: If ``True``, the model handles the missing
            values, marked by ``missing``, with a learned contribution per
            term.

    Raises:
        TypeError: if a size is not an integer, or if ``missing_values``
            is not a ``bool``.
        ValueError: if a size is lower than 1, if ``num_classes`` is
            lower than 2, if ``activation`` is not ``'relu'`` or
            ``'exu'``, if ``activation`` is ``'exu'`` and
            ``hidden_sizes`` is empty, or if ``dropout`` or
            ``feature_dropout`` is not in ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput`` with 4 outputs for a regression,
            or ``num_classes`` for a classification.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import EviNAM
        >>> model = EviNAM(num_features=3, hidden_sizes=(8,))
        >>> model(torch.zeros(5, 3)).prediction.shape
        torch.Size([5, 4])
        >>> model = EviNAM(num_features=3, num_classes=2, hidden_sizes=(8,))
        >>> model(torch.zeros(5, 3)).prediction.shape
        torch.Size([5, 2])

        ```
    """

    def __init__(
        self,
        num_features: int,
        *,
        num_classes: int | None = None,
        pairs: str | Sequence[Sequence[int]] = (),
        hidden_sizes: Sequence[int] = (64, 64, 32),
        activation: str = "relu",
        dropout: float = 0.0,
        feature_dropout: float = 0.0,
        missing_values: bool = False,
    ) -> None:
        if num_classes is not None:
            validate_int(num_classes, name="num_classes")
            validate_ge(num_classes, 2, name="num_classes")
        super().__init__(
            num_features,
            4 if num_classes is None else num_classes,
            pairs=pairs,
            hidden_sizes=hidden_sizes,
            activation=activation,
            dropout=dropout,
            feature_dropout=feature_dropout,
            missing_values=missing_values,
        )
        self.num_classes = num_classes
        # Saved: it says how the outputs are read. 0 stands for a regression.
        self.register_buffer("saved_num_classes", torch.tensor(num_classes or 0))
        self.saved_num_classes: torch.Tensor
        self.register_load_state_dict_pre_hook(_check_num_classes)

    @property
    def intercept(self) -> torch.Tensor:
        r"""The intercept, of shape ``(num_outputs,)``."""
        activated = self._activate(self.bias)
        if self.num_classes is None:
            unit = activated.new_tensor([0.0, 0.0, 1.0, 0.0])
        else:
            unit = activated.new_ones(self.num_outputs)
        return activated + unit

    def transform_contributions(self, contributions: torch.Tensor) -> torch.Tensor:
        r"""Apply the activation of each parameter to each term.

        Args:
            contributions: The contributions, of shape
                ``(batch_size, num_terms, num_outputs)``.

        Returns:
            The activated contributions, of the same shape.
        """
        return self._activate(contributions)

    def _activate(self, values: torch.Tensor) -> torch.Tensor:
        r"""Apply the activation of each parameter.

        Args:
            values: The raw values, of shape ``(*, num_outputs)``.

        Returns:
            For a regression, the first column unchanged and the
                ``softplus`` of the others. For a classification, the
                ``softplus`` of all of them.
        """
        positive = functional.softplus(values)
        if self.num_classes is not None:
            return positive
        return torch.cat([values[..., :1], positive[..., 1:]], dim=-1)


def _check_num_classes(
    module: EviNAM,
    state_dict: dict[str, torch.Tensor],
    prefix: str,
    *args: object,  # noqa: ARG001
) -> None:
    r"""Check that a state dict has the number of classes of the model,
    before it is loaded.

    Args:
        module: The model that loads the state dict.
        state_dict: The state dict.
        prefix: The prefix of the keys of the model.
        args: The other arguments of the hook, which are not used.

    Raises:
        RuntimeError: if the state dict has another number of classes.
    """
    msg = (
        "The state dict does not have the number of classes of the model: build the model with "
        f"the same num_classes, it has {module.num_classes}"
    )
    check_state_buffer(
        state_dict, f"{prefix}saved_num_classes", module.saved_num_classes, message=msg
    )
