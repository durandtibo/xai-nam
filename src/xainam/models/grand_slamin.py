r"""Contain a pairwise model with binary gates on its terms, as in GRAND-
SLAMIN.

Reference: GRAND-SLAMIN' Interpretable Additive Modeling with Structural
Constraints. Ibrahim S., Afriat G., Behdin K., Mazumder R. NeurIPS 2023.
(https://proceedings.neurips.cc/paper_files/paper/2023/file/c057cb81b8d3c67093427bf1c16a4e9f-Paper-Conference.pdf)
"""

from __future__ import annotations

__all__ = ["GrandSlamin"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_in
from torch import nn

from xainam.models.nam import NAM
from xainam.nn import SmoothStep
from xainam.utils.state import save_config

if TYPE_CHECKING:
    from collections.abc import Sequence

    from xainam.data import Schema
    from xainam.models.additive import AdditiveModel
    from xainam.tasks import Task

_HIERARCHY = ("none", "weak", "strong")


class GrandSlamin(NAM):
    r"""Implement a ``NAM`` with pairs whose terms are selected by gates, trained
    with the rest of the model.

    Each term has a gate ``z = S(mu)``, where ``S`` is the smooth-step
    function and ``mu`` a parameter. The contribution of a main effect is
    multiplied by its gate. The contribution of the pair ``(j, k)`` is
    multiplied by ``z_jk`` without hierarchy, by
    ``(z_j + z_k - z_j z_k) z_jk`` with a weak hierarchy, and by
    ``z_j z_k z_jk`` with a strong one. Train it with
    ``GateSelectionPenalty``, which pushes the gates towards zero, and
    ``GateEntropyPenalty``, which pushes them towards 0 or 1. A term with
    a gate equal to zero has no effect on the predictions once the model
    is centered.

    The paper uses soft trees as shape functions; this model uses the
    subnetworks of the Neural Additive Models. To screen the pairs of a
    large problem before training, use ``interaction_strength``.

    The ``state_dict`` stores ``hierarchy`` and ``gamma``, so it only
    loads into a model with the same values.

    Args:
        schema: The schema of the features.
        task: The task of the model, which gives the number of outputs.
        pairs: The pairs of feature indices, or ``'all'`` for all of
            them.
        hierarchy: ``'none'``, ``'weak'`` or ``'strong'``.
        gamma: The width of the smooth-step function of the gates.
        hidden_sizes: The number of units of each hidden layer of the
            subnetworks.
        activation: The type of the first hidden layer: ``'relu'`` or
            ``'exu'``.
        dropout: The dropout probability inside the subnetworks.
        term_dropout: The probability to drop a whole subnetwork
            during training.
        missing_values: If ``True``, the model handles the missing
            values, marked by ``missing``, with a learned contribution per
            term.

    Raises:
        TypeError: if a size or a feature index is not an integer, or if ``missing_values``
            is not a ``bool``.
        ValueError: if a size is lower than 1, if a pair is invalid or
            appears twice, if ``hierarchy`` or ``activation`` is unknown,
            if ``activation`` is ``'exu'`` and ``hidden_sizes`` is empty,
            if ``gamma`` is not finite and strictly positive, or if
            ``dropout`` or ``term_dropout`` is not in ``[0, 1)``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> import torch
        >>> from xainam.models import GrandSlamin
        >>> from xainam.tasks import Regression
        >>> model = GrandSlamin(schema=Schema.numeric(3), task=Regression(), hierarchy="strong", hidden_sizes=(8,))
        >>> model(torch.zeros(5, 3)).contributions.shape
        torch.Size([5, 6, 1])
        >>> model.gates().shape
        torch.Size([6])

        ```
    """

    def __init__(
        self,
        schema: Schema,
        task: Task,
        *,
        pairs: str | Sequence[Sequence[int]] = "all",
        hierarchy: str = "none",
        gamma: float = 1.0,
        hidden_sizes: Sequence[int] = (64, 64, 32),
        activation: str = "relu",
        dropout: float = 0.0,
        term_dropout: float = 0.0,
        missing_values: bool = False,
    ) -> None:
        super().__init__(
            schema,
            task,
            pairs=pairs,
            hidden_sizes=hidden_sizes,
            activation=activation,
            dropout=dropout,
            term_dropout=term_dropout,
            missing_values=missing_values,
        )
        validate_in(hierarchy, _HIERARCHY, name="hierarchy")
        self.register_buffer(
            "pair_index",
            torch.tensor(self.pairs, dtype=torch.long).reshape(-1, 2),
            persistent=False,
        )
        self.pair_index: torch.Tensor
        self.hierarchy = hierarchy
        self.smooth_step: SmoothStep = SmoothStep(gamma)
        self.gate_weight: nn.Parameter = nn.Parameter(torch.empty(self.num_terms))
        nn.init.uniform_(self.gate_weight, -gamma / 100, gamma / 100)
        save_config(self, hierarchy=hierarchy, gamma=self.smooth_step.gamma)

    def gates(self) -> torch.Tensor:
        r"""Return the gate of each term, before the hierarchy.

        Returns:
            The values ``S(mu)``, in ``[0, 1]``, of shape
                ``(num_terms,)``, in the order of ``terms``.
        """
        return self.smooth_step(self.gate_weight)

    def structural_parameters(self) -> list[nn.Parameter]:
        r"""Return the intercept and the parameters of the gates, which
        are not weights.

        Returns:
            ``bias`` and ``gate_weight``.
        """
        return [*super().structural_parameters(), self.gate_weight]

    @torch.no_grad()
    def copy_terms(self, source: AdditiveModel) -> None:
        r"""Copy the terms of another model, and the gates of these terms
        if it is a ``GrandSlamin``.

        Args:
            source: The model to copy. It is not modified.

        Raises:
            ValueError: in the cases of ``AdditiveModel.copy_terms``.
            RuntimeError: if two matching blocks do not have parameters
                of the same shapes.
        """
        super().copy_terms(source)
        if isinstance(source, GrandSlamin):
            rows = self._matching_terms(source)
            indices = [index for index, _ in rows]
            source_indices = [index for _, index in rows]
            self.gate_weight[indices] = source.gate_weight[source_indices].to(self.gate_weight)

    def effective_gates(self) -> torch.Tensor:
        r"""Return the factor that multiplies the contribution of each
        term, with the hierarchy.

        Returns:
            The factors, of shape ``(num_terms,)``, in the order of
                ``terms``.
        """
        gates = self.gates()
        if self.hierarchy == "none":
            return gates
        mains, pairs = gates[: self.num_features], gates[self.num_features :]
        first, second = mains[self.pair_index[:, 0]], mains[self.pair_index[:, 1]]
        both = first * second
        parents = both if self.hierarchy == "strong" else first + second - both
        return torch.cat([mains, parents * pairs])

    def transform_contributions(self, contributions: torch.Tensor) -> torch.Tensor:
        r"""Multiply the contribution of each term by its effective gate.

        Args:
            contributions: The contributions, of shape
                ``(batch_size, num_terms, num_outputs)``.

        Returns:
            The gated contributions, of the same shape.
        """
        return contributions * self.effective_gates().unsqueeze(-1)
