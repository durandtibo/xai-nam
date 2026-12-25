r"""Contain the ensemble of additive models."""

from __future__ import annotations

__all__ = ["Ensemble"]

from typing import TYPE_CHECKING

import torch
from torch import nn

from xainam.models import AdditiveOutput, BaseAdditiveModel

if TYPE_CHECKING:
    from collections.abc import Iterable


class Ensemble(nn.Module):
    r"""Average additive models that have the same terms.

    The Neural Additive Models paper averages NAMs trained with
    different random seeds. The average of additive models is an
    additive model: its bias and contributions are the averages of
    those of its members, so it can be explained like any other model.
    The spread of the members is available with
    ``member_contributions``.

    The members are trained separately, for example with
    ``AdditiveLightningModule``.

    Args:
        models: The members. They must have the same ``num_features``,
            ``num_outputs`` and ``terms``.

    Raises:
        ValueError: if there is no model, or if the models do not have
            the same features, outputs and terms.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import NAM
        >>> from xainam.training import Ensemble
        >>> ensemble = Ensemble([NAM(num_features=3) for _ in range(5)])
        >>> ensemble(torch.zeros(4, 3)).prediction.shape
        torch.Size([4, 1])
        >>> ensemble.member_contributions(torch.zeros(4, 3)).shape
        torch.Size([5, 4, 3, 1])

        ```
    """

    def __init__(self, models: Iterable[BaseAdditiveModel]) -> None:
        super().__init__()
        members = list(models)
        if not members:
            msg = "An ensemble needs at least one model"
            raise ValueError(msg)
        first = members[0]
        for model in members[1:]:
            if (model.num_features, model.num_outputs, model.terms) != (
                first.num_features,
                first.num_outputs,
                first.terms,
            ):
                msg = "All the models must have the same num_features, num_outputs and terms"
                raise ValueError(msg)
        self.num_features = first.num_features
        self.num_outputs = first.num_outputs
        self.terms = first.terms
        self.models: nn.ModuleList = nn.ModuleList(members)

    @property
    def members(self) -> list[BaseAdditiveModel]:
        r"""The members of the ensemble."""
        return [model for model in self.models if isinstance(model, BaseAdditiveModel)]

    @property
    def num_terms(self) -> int:
        r"""The number of terms."""
        return len(self.terms)

    @property
    def bias(self) -> torch.Tensor:
        r"""The average of the biases of the members, of shape
        ``(num_outputs,)``."""
        return torch.stack([model.bias for model in self.members]).mean(dim=0)

    @property
    def intercept(self) -> torch.Tensor:
        r"""The average of the intercepts of the members, of shape
        ``(num_outputs,)``."""
        return torch.stack([model.intercept for model in self.members]).mean(dim=0)

    @property
    def is_centered(self) -> bool:
        r"""Indicate if all the members are centered."""
        return all(model.is_centered for model in self.members)

    def center(self, data: torch.Tensor) -> None:
        r"""Center each member on the data, without changing the
        predictions.

        The average of centered models is centered.

        Args:
            data: The features, of shape
                ``(num_samples, num_features)``.

        Raises:
            ValueError: if ``data`` does not have the shape
                ``(num_samples, num_features)`` or has no sample.
        """
        for model in self.members:
            model.center(data)

    def forward(self, input: torch.Tensor) -> AdditiveOutput:  # noqa: A002
        r"""Average the outputs of the members.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``.

        Returns:
            The averaged prediction and contributions.

        Raises:
            ValueError: if ``input`` does not have the shape
                ``(batch_size, num_features)``.
        """
        outputs = [model(input) for model in self.members]
        return AdditiveOutput(
            prediction=torch.stack([output.prediction for output in outputs]).mean(dim=0),
            contributions=torch.stack([output.contributions for output in outputs]).mean(dim=0),
        )

    def member_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Compute the contributions of each member.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``.

        Returns:
            The contributions, of shape
                ``(num_members, batch_size, num_terms, num_outputs)``.

        Raises:
            ValueError: if ``input`` does not have the shape
                ``(batch_size, num_features)``.
        """
        return torch.stack([model(input).contributions for model in self.members])
