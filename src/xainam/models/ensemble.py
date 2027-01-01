r"""Contain the ensemble of additive models."""

from __future__ import annotations

__all__ = ["Ensemble"]

from typing import TYPE_CHECKING, Any

import torch
from coola.equality import objects_are_equal
from torch import nn

from xainam.models.additive import AdditiveModel
from xainam.models.blocks import Block
from xainam.utils.device import move_to_device
from xainam.utils.missing import call_with_mask, split_with_mask
from xainam.utils.mode import module_mode
from xainam.utils.validation import validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from xainam.tasks import Task


def _same_task(first: Task, second: Task) -> bool:
    r"""Indicate if two tasks read the outputs of a model in the same
    way.

    Args:
        first: The first task.
        second: The second task.

    Returns:
        ``True`` if the tasks have the same class, the same arguments
            and the same state.
    """
    return (
        type(first) is type(second)
        and first.num_outputs == second.num_outputs
        and first.extra_repr() == second.extra_repr()
        and objects_are_equal(first.state_dict(), second.state_dict())
    )


class _MeanTerms(Block):
    r"""Implement the terms of ``Ensemble``: the averages of the terms of
    its members.

    Args:
        terms: The terms of the members.
        models: The members.
    """

    def __init__(self, terms: Sequence[Sequence[int]], models: Iterable[AdditiveModel]) -> None:
        super().__init__(terms)
        self.models: nn.ModuleList = nn.ModuleList(models)
        # The members handle the missing values themselves.
        self.handles_missing = all(model.handles_missing for model in self.members)

    @property
    def members(self) -> list[AdditiveModel]:
        r"""The members of the ensemble."""
        return [model for model in self.models if isinstance(model, AdditiveModel)]

    def config(self) -> dict[str, Any]:
        r"""Raise: the block holds whole models, so it has no
        configuration.

        Raises:
            TypeError: always.
        """
        msg = f"The {type(self).__qualname__} has no configuration"
        raise TypeError(msg)

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        # The members read every NaN as missing: the ensemble rejects the ones that are not
        # masked.
        mask = torch.isnan(input) if self.handles_missing else None
        return self.member_contributions(input, missing=mask).mean(dim=0)

    def member_contributions(
        self,
        input: torch.Tensor,  # noqa: A002
        *,
        missing: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""Compute the contributions of each member.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``.
            missing: The mask of the missing values, or ``None``.

        Returns:
            The contributions, of shape
                ``(num_members, batch_size, num_terms, num_outputs)``.
        """
        return torch.stack(
            [call_with_mask(model, input, missing).contributions for model in self.members]
        )

    def weights(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        r"""Return the term parameters of all the members.

        Returns:
            Pairs of a parameter and the index of the term of each of its
                rows.
        """
        return [group for model in self.members for group in model.weights()]

    def roughness(self) -> torch.Tensor:
        r"""Return the roughness of the terms, summed over the members.

        Returns:
            The roughness, of shape ``(num_terms,)``.
        """
        return torch.stack([model.roughness() for model in self.members]).sum(dim=0)


class Ensemble(AdditiveModel):
    r"""Average additive models that have the same terms.

    The Neural Additive Models paper averages NAMs trained with
    different random seeds. The average of additive models is an
    additive model: its bias and contributions are the averages of
    those of its members, so it can be explained like any other model.
    The spread of the members is available with
    ``member_contributions``.

    It is an ``AdditiveModel``, so every tool that takes a model takes
    an ensemble: terms can be switched off, and the term parameters of
    the members are those of the ensemble, for the penalties on whole
    terms. Its intercept is the average of the intercepts of the members, plus
    its own ``bias``, which is zero and does not require a gradient:
    read ``intercept``, not ``bias``.

    The members are trained separately, for example with ``fit``, which
    raises a ``TypeError`` for an ensemble. Each one handles the missing values
    itself: build the members with ``missing_values=True``. The ensemble
    only accepts the ``missing`` mask if all of them handle the missing
    values.

    Each member scales the features itself: the ``scaler`` of the
    ensemble stays the identity, and ``initialize`` initializes the
    members.

    Args:
        models: The members. They must have the same schema,
            ``num_outputs`` and ``terms``, and the same task: its class, its
            arguments and its state.

    Raises:
        ValueError: if there is no model, if the models do not have
            the same features, outputs and terms, or if they do not have
            the same task.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> import torch
        >>> from xainam.models import NAM, Ensemble
        >>> from xainam.tasks import Regression
        >>> ensemble = Ensemble([NAM(schema=Schema.numeric(3), task=Regression()) for _ in range(5)])
        >>> ensemble(torch.zeros(4, 3)).outputs.shape
        torch.Size([4, 1])
        >>> ensemble.member_contributions(torch.zeros(4, 3)).shape
        torch.Size([5, 4, 3, 1])

        ```
    """

    def __init__(self, models: Iterable[AdditiveModel]) -> None:
        members = list(models)
        if not members:
            msg = "An ensemble needs at least one model"
            raise ValueError(msg)
        first = members[0]
        for model in members[1:]:
            if (model.schema, model.num_outputs, model.terms) != (
                first.schema,
                first.num_outputs,
                first.terms,
            ):
                msg = "All the models must have the same schema, num_outputs and terms"
                raise ValueError(msg)
            if not _same_task(model.task, first.task):
                msg = "All the models must have the same task, with the same arguments and state"
                raise ValueError(msg)
        super().__init__(first.schema, [_MeanTerms(first.terms, members)], first.task)
        # Only the own tensors of the ensemble are converted: the members are not modified.
        self.bias.data = self.bias.data.to(first.bias)
        # A trained bias would learn the intercept that the members already have.
        self.bias.requires_grad_(False)
        self.scaler.to(first.bias)
        self.saved_config = self.saved_config.to(first.bias.device)
        self.constants = self.constants.to(first.bias)
        self.active = self.active.to(first.bias.device)
        self.handled_terms = self.handled_terms.to(first.bias.device)
        self.term_features = self.term_features.to(first.bias.device)

    @property
    def initialized(self) -> bool:
        r"""Indicate if all the members are initialized."""
        return all(model.initialized for model in self.members)

    def initialize(
        self,
        features: torch.Tensor,
        target: torch.Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
        missing: torch.Tensor | None = None,
    ) -> None:
        r"""Initialize each member on the raw features. The ensemble has
        no data to set up: its ``scaler`` stays the identity.

        Args:
            features: The features, of shape
                ``(num_samples, num_features)``.
            target: The targets, given to each member.
            generator: The random number generator of the members.
            missing: The mask of the missing values of ``features``.

        Raises:
            RuntimeError: if a member is already ``initialized``. No
                member is then modified.
            ValueError: if a member rejects the features or the mask.
        """
        if any(model.initialized for model in self.members):
            msg = "A member of the ensemble is already initialized"
            raise RuntimeError(msg)
        for model in self.members:
            model.initialize(features, target, generator=generator, missing=missing)

    def _scale(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Return the features unchanged: each member scales them, in
        their own precision.

        Args:
            input: The features, in their raw units.

        Returns:
            ``input``.
        """
        return input

    def activate_contributions(self, contributions: torch.Tensor) -> torch.Tensor:
        r"""Return the contributions, which the members already activated.

        Args:
            contributions: The mean contributions of the members.

        Returns:
            The contributions unchanged.
        """
        return contributions

    def _mean_block(self) -> _MeanTerms:
        r"""Return the block that averages the members.

        Returns:
            The block.
        """
        return self._find_block(_MeanTerms)

    @property
    def members(self) -> list[AdditiveModel]:
        r"""The members of the ensemble."""
        return self._mean_block().members

    @property
    def intercept(self) -> torch.Tensor:
        r"""The average of the intercepts of the members, of shape
        ``(num_outputs,)``."""
        return self.bias + torch.stack([model.intercept for model in self.members]).mean(dim=0)

    @torch.no_grad()
    def member_contributions(
        self,
        input: torch.Tensor,  # noqa: A002
        *,
        missing: torch.Tensor | None = None,
        batch_size: int = 4096,
    ) -> torch.Tensor:
        r"""Compute the contributions of each member.

        A term switched off in the ensemble has the constant of the
        ensemble for every member, so the mean over the members is the
        contribution of the ensemble. Each batch is moved to the device
        of the model, so the data can stay on another device. The
        members are evaluated without dropout and without gradients, and
        their modes are restored.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``.
            missing: The mask of the missing values, as in ``forward``.
            batch_size: The number of rows evaluated at once.

        Returns:
            The contributions, of shape
                ``(num_members, batch_size, num_terms, num_outputs)``,
                on the device of ``input``.

        Raises:
            TypeError: if ``batch_size`` is not an integer.
            ValueError: if ``batch_size`` is lower than 1, if ``input`` does not have the shape
                ``(batch_size, num_features)``, if ``missing`` does not
                have the shape of ``input`` or the type ``bool``, or if
                ``missing`` is given and a member does not handle the
                missing values.
        """
        validate_positive_int(batch_size, name="batch_size")
        if missing is not None:
            input = self._apply_missing(input, missing)  # noqa: A001
        block = self._mean_block()
        batches = []
        with module_mode(self):
            self.eval()
            for batch, mask in split_with_mask(input, missing, batch_size):
                values = move_to_device(batch, self)
                contributions = block.member_contributions(
                    values, missing=None if mask is None else mask.to(values.device)
                )
                contributions = torch.where(
                    self.active.unsqueeze(-1), contributions, self.constants
                )
                batches.append(contributions.to(input.device))
        return torch.cat(batches, dim=1)
