r"""Contain NODE-GAM, an additive model made of differentiable oblivious
decision trees.

Reference: NODE-GAM: Neural Generalized Additive Model for Interpretable
Deep Learning. Chang C.-H., Caruana R., Goldenberg A. ICLR 2022. (
https://arxiv.org/pdf/2106.01613)
"""

from __future__ import annotations

__all__ = ["NODEGAM"]

import math
from typing import TYPE_CHECKING, Any

import torch
from coola.validation import validate_finite, validate_gt, validate_isinstance, validate_le
from torch import nn
from torch.nn import functional

from xainam.data import Schema
from xainam.models.additive import AdditiveModel
from xainam.models.blocks import Block
from xainam.models.registry import register_block
from xainam.nn import entmax15, entmoid15
from xainam.tasks import Task
from xainam.utils.terms import main_effect_terms
from xainam.utils.validation import validate_positive_int, validate_probability

if TYPE_CHECKING:
    from collections.abc import Iterator


@register_block
class _TreeTerms(Block):
    r"""Implement the terms of ``NODEGAM``: the main effects computed by
    layers of oblivious trees that each choose one feature.

    Args:
        num_features: The number of input features.
        task: The task of the model, which gives the number of outputs.
        num_layers: The number of layers.
        num_trees: The number of trees of each layer.
        depth: The depth of the trees.
        attention_dim: The size of the attention between the trees, or
            ``None`` for no attention.
        output_dropout: The dropout probability of the outputs of the
            trees.
        last_dropout: The dropout probability of the last weights.
        min_temperature: The temperature at the end of the annealing.
        anneal_steps: The number of training steps of the annealing.
    """

    def __init__(
        self,
        num_features: int,
        num_outputs: int,
        *,
        num_layers: int,
        num_trees: int,
        depth: int,
        attention_dim: int | None,
        output_dropout: float,
        last_dropout: float,
        min_temperature: float,
        anneal_steps: int,
    ) -> None:
        super().__init__(main_effect_terms(num_features))
        self.num_features = num_features
        self.min_temperature = float(min_temperature)
        self.anneal_steps = anneal_steps
        self.num_outputs = num_outputs
        self.arguments: dict[str, Any] = {
            "num_features": num_features,
            "num_outputs": num_outputs,
            "num_layers": num_layers,
            "num_trees": num_trees,
            "depth": depth,
            "attention_dim": attention_dim,
            "output_dropout": float(output_dropout),
            "last_dropout": float(last_dropout),
            "min_temperature": float(min_temperature),
            "anneal_steps": anneal_steps,
        }
        self.layers: nn.ModuleList = nn.ModuleList(
            _ObliviousTreeLayer(
                num_features,
                num_trees,
                depth,
                num_previous=i * num_trees,
                attention_dim=attention_dim,
            )
            for i in range(num_layers)
        )
        self.output_dropout: nn.Dropout = nn.Dropout(output_dropout)
        self.last_dropout = float(last_dropout)
        self.weight: nn.Parameter = nn.Parameter(torch.empty(num_layers * num_trees, num_outputs))
        nn.init.xavier_uniform_(self.weight)
        self.register_buffer("num_steps", torch.zeros((), dtype=torch.long))
        self.num_steps: torch.Tensor

    def config(self) -> dict[str, Any]:
        r"""Return the arguments that rebuild the block.

        Returns:
            The arguments, as JSON types.
        """
        return dict(self.arguments)

    @property
    def temperature(self) -> torch.Tensor:
        r"""The temperature of the choice of the features during
        training, which decreases exponentially from ``1`` to
        ``min_temperature``."""
        progress = (self.num_steps / self.anneal_steps).clamp(max=1.0)
        return torch.exp(progress * math.log(self.min_temperature))

    @torch.no_grad()
    def initialize(
        self, features: torch.Tensor, *, generator: torch.Generator | None = None
    ) -> None:
        r"""Set the thresholds and the scales of the splits from a batch
        of data.

        The threshold of a split is a random quantile of the values that
        its tree reads on the data, and its scale the largest distance of
        these values to the threshold, so no sample starts in the flat
        part of the split.

        Args:
            features: The features, of shape
                ``(num_samples, num_features)``. A missing value (NaN) is
                replaced by an observed value of the same feature, drawn
                at random. The paper uses at least 1000 samples.
            generator: The random number generator that draws the
                quantiles and the replacements of the missing values.

        Raises:
            ValueError: if a feature has no observed value.
        """
        features = _resample_missing(features, generator=generator)
        for _ in self._run_layers(features, hard=False, initialize=True, generator=generator):
            pass

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        outputs, selectors = [], []
        for output, selector in self._run_layers(input, hard=not self.training):
            outputs.append(self.output_dropout(output))
            selectors.append(selector)
        if self.training:
            # A new tensor, not ``add_``: the compiled backward computes the temperature again
            # from the buffer of this step.
            self.num_steps = self.num_steps + 1
        weight = functional.dropout(self.weight, self.last_dropout, self.training)
        return torch.einsum(
            "nk,fk,ko->nfo", torch.cat(outputs, dim=1), torch.cat(selectors, dim=1), weight
        )

    def _run_layers(
        self,
        input: torch.Tensor,  # noqa: A002
        *,
        hard: bool,
        initialize: bool = False,
        generator: torch.Generator | None = None,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        r"""Apply the layers one after the other.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``.
            hard: If ``True``, each tree uses its most likely feature.
                Otherwise the choice is soft, and hard once the minimal
                temperature is reached.
            initialize: If ``True``, initialize the splits of each layer
                before applying it.
            generator: The random number generator of the
                initialization.

        Yields:
            The outputs of the trees of each layer, of shape
                ``(batch_size, num_trees)``, and the weight of each
                feature in each tree, of shape
                ``(num_features, num_trees)``.
        """
        dtype = torch.promote_types(self.weight.dtype, torch.float32)
        features = input.to(dtype)
        previous = features[:, :0]
        previous_selectors = features.new_zeros((self.num_features, 0))
        temperature, soft = None, None
        if not hard:
            temperature = self.temperature.to(dtype)
            # The choice becomes hard at the end of the annealing.
            soft = temperature > self.min_temperature
        for layer in self.layers:
            output, selector = layer(
                features,
                previous,
                previous_selectors,
                temperature=temperature,
                soft=soft,
                initialize=initialize,
                generator=generator,
            )
            yield output.to(input.dtype), selector.to(input.dtype)
            previous = torch.cat([previous, output], dim=1)
            previous_selectors = torch.cat([previous_selectors, selector], dim=1)


def _resample_missing(
    features: torch.Tensor, *, generator: torch.Generator | None = None
) -> torch.Tensor:
    r"""Replace each missing value by an observed value of its feature.

    Args:
        features: The features, of shape
            ``(num_samples, num_features)``, where NaN marks a missing
            value.
        generator: The random number generator that draws the values.
            ``None`` uses the global generator of the device of
            ``features``.

    Returns:
        ``features`` itself without missing value, otherwise a copy
            whose missing values are replaced.

    Raises:
        ValueError: if a feature has no observed value.
    """
    missing = torch.isnan(features)
    if not missing.any():
        return features
    empty = missing.all(dim=0).nonzero().flatten().tolist()
    if empty:
        msg = f"The features {empty} have no observed value"
        raise ValueError(msg)
    result = features.clone()
    device = features.device if generator is None else generator.device
    for column in missing.any(dim=0).nonzero().flatten().tolist():
        rows = missing[:, column]
        observed = features[~rows, column]
        index = torch.randint(len(observed), (int(rows.sum()),), generator=generator, device=device)
        result[rows, column] = observed[index.to(observed.device)]
    return result


class NODEGAM(AdditiveModel):
    r"""Implement NODE-GAM: layers of differentiable oblivious decision
    trees where each tree uses a single feature.

    Each tree learns which feature it uses, and all its splits use it.
    The layers are densely connected: a tree also reads the outputs of
    the trees of the previous layers that use the same feature,
    optionally weighted by an attention. The prediction is a linear
    combination of the outputs of all the trees, and the contribution of
    a feature is the part of its trees.

    During training, the choice of the feature is soft, with an entmax
    over the features whose temperature decreases from ``1`` to
    ``min_temperature`` over the first ``anneal_steps`` forward passes in
    training mode, which are counted in the model. It is a hard choice
    once the temperature is reached, and always in evaluation mode. So
    the terms only depend on their feature in evaluation mode and after
    annealing, not during annealing.

    Scale the features, for example with a quantile transformation as in
    the paper, and call ``initialize`` on a batch of the training data
    before training.

    Args:
        schema: The schema of the features.
        task: The task of the model, which gives the number of outputs.
        num_layers: The number of layers.
        num_trees: The number of trees of each layer.
        depth: The number of splits of each tree.
        attention_dim: The size of the attention between the layers
            (AB-GAM). ``None`` means no attention.
        output_dropout: The dropout probability of the outputs of the
            trees.
        last_dropout: The dropout probability of the weights of the last
            linear combination.
        min_temperature: The temperature at which the choice of the
            features becomes hard.
        anneal_steps: The number of training forward passes to reach it.
        term_dropout: The probability to drop a whole term during
            training.
        missing_values: If ``True``, the model handles the missing
            values, marked by ``missing``, with a learned contribution per
            term.

    Raises:
        TypeError: if a size is not an integer, or if ``missing_values``
            is not a ``bool``.
        ValueError: if a size is lower than 1, if a dropout probability
            is not in ``[0, 1)``, or if ``min_temperature`` is not in
            ``(0, 1]``.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> import torch
        >>> from xainam.models import NODEGAM
        >>> from xainam.tasks import Regression
        >>> model = NODEGAM(schema=Schema.numeric(8), task=Regression(), num_layers=2, num_trees=32, depth=3)
        >>> model.initialize(torch.rand(100, 8, generator=torch.Generator().manual_seed(0)))
        >>> model(torch.zeros(5, 8)).contributions.shape
        torch.Size([5, 8, 1])

        ```
    """

    def __init__(
        self,
        schema: Schema,
        task: Task,
        *,
        num_layers: int = 3,
        num_trees: int = 500,
        depth: int = 4,
        attention_dim: int | None = None,
        output_dropout: float = 0.0,
        last_dropout: float = 0.0,
        min_temperature: float = 0.01,
        anneal_steps: int = 4000,
        term_dropout: float = 0.0,
        missing_values: bool = False,
    ) -> None:
        validate_isinstance(schema, Schema, name="schema")
        num_features = len(schema)
        validate_positive_int(num_layers, name="num_layers")
        validate_positive_int(num_trees, name="num_trees")
        validate_positive_int(depth, name="depth")
        if attention_dim is not None:
            validate_positive_int(attention_dim, name="attention_dim")
        validate_probability(output_dropout, name="output_dropout")
        validate_probability(last_dropout, name="last_dropout")
        validate_finite(min_temperature, name="min_temperature")
        validate_gt(min_temperature, 0.0, name="min_temperature")
        validate_le(min_temperature, 1.0, name="min_temperature")
        validate_positive_int(anneal_steps, name="anneal_steps")
        validate_isinstance(task, Task, name="task")
        num_outputs = task.num_outputs
        block = _TreeTerms(
            num_features,
            num_outputs,
            num_layers=num_layers,
            num_trees=num_trees,
            depth=depth,
            attention_dim=attention_dim,
            output_dropout=output_dropout,
            last_dropout=last_dropout,
            min_temperature=min_temperature,
            anneal_steps=anneal_steps,
        )
        super().__init__(
            schema,
            [block],
            task,
            term_dropout=term_dropout,
            missing_values=missing_values,
        )
        self.min_temperature = block.min_temperature
        self.anneal_steps = anneal_steps

    @property
    def temperature(self) -> torch.Tensor:
        r"""The temperature of the choice of the features during
        training, which decreases exponentially from ``1`` to
        ``min_temperature``."""
        return self._find_block(_TreeTerms).temperature


class _ObliviousTreeLayer(nn.Module):
    r"""Implement a layer of oblivious decision trees that each use one
    feature.

    All the nodes of a level of an oblivious tree share their split, so a
    tree of depth ``d`` has ``d`` splits and ``2**d`` leaves.

    Args:
        num_features: The number of features.
        num_trees: The number of trees.
        depth: The number of splits of each tree.
        num_previous: The number of trees of the previous layers.
        attention_dim: The size of the attention over the previous
            trees, or ``None``.
    """

    def __init__(
        self,
        num_features: int,
        num_trees: int,
        depth: int,
        *,
        num_previous: int = 0,
        attention_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.logits: nn.Parameter = nn.Parameter(torch.rand(num_features, num_trees))
        self.thresholds: nn.Parameter = nn.Parameter(torch.rand(num_trees, depth) * 2 - 1)
        self.log_scales: nn.Parameter = nn.Parameter(torch.zeros(num_trees, depth))
        self.responses: nn.Parameter = nn.Parameter(torch.randn(num_trees, 2**depth))
        self.register_parameter("key", None)
        self.register_parameter("query", None)
        if num_previous > 0 and attention_dim is not None:
            self.key: nn.Parameter | None = nn.Parameter(torch.rand(num_previous, attention_dim))
            self.query: nn.Parameter | None = nn.Parameter(torch.rand(attention_dim, num_trees))
        leaves = torch.arange(2**depth)
        bits = (leaves.unsqueeze(0) >> torch.arange(depth).unsqueeze(1)) & 1
        codes = torch.stack([bits, 1 - bits], dim=-1).to(torch.get_default_dtype())
        self.register_buffer("codes", codes, persistent=False)
        self.codes: torch.Tensor

    def structural_parameters(self) -> list[nn.Parameter]:
        r"""Return the parameters of the choice of the features, of the
        splits and of the attention, which are not weights.

        Returns:
            ``logits``, ``thresholds``, ``log_scales`` and, with an
                attention, ``key`` and ``query``.
        """
        parameters = [self.logits, self.thresholds, self.log_scales]
        if self.key is None or self.query is None:
            return parameters
        return [*parameters, self.key, self.query]

    def forward(
        self,
        features: torch.Tensor,
        previous: torch.Tensor,
        previous_selectors: torch.Tensor,
        *,
        temperature: torch.Tensor | None = None,
        soft: torch.Tensor | None = None,
        initialize: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Apply the trees of the layer.

        Args:
            features: The features, of shape
                ``(batch_size, num_features)``.
            previous: The outputs of the previous trees, of shape
                ``(batch_size, num_previous)``.
            previous_selectors: The weights of the features in the
                previous trees, of shape
                ``(num_features, num_previous)``.
            temperature: The temperature of a soft choice of the
                features, or ``None`` for a hard one.
            soft: A boolean scalar which keeps the soft choice if
                ``True``. It is required with ``temperature``.
            initialize: If ``True``, set the splits from the values read
                on this batch before applying the trees.
            generator: The random number generator of the
                initialization.

        Returns:
            The outputs of the trees, of shape
                ``(batch_size, num_trees)``, and the weight of each
                feature in each tree, of shape
                ``(num_features, num_trees)``.
        """
        selector = self._select(None)
        if temperature is not None and soft is not None:
            selector = torch.where(soft, self._select(temperature), selector)
        values = self._read(features @ selector, selector, previous, previous_selectors)
        if initialize:
            self._initialize(values, generator=generator)
        return self._respond(values), selector

    def _read(
        self,
        values: torch.Tensor,
        selector: torch.Tensor,
        previous: torch.Tensor,
        previous_selectors: torch.Tensor,
    ) -> torch.Tensor:
        r"""Add the outputs of the previous trees that use the same
        feature to the value read by each tree.

        Args:
            values: The feature value of each tree, of shape
                ``(batch_size, num_trees)``.
            selector: The weights of the features in the trees.
            previous: The outputs of the previous trees.
            previous_selectors: The weights of the features in the
                previous trees.

        Returns:
            The values read by the trees, of shape
                ``(batch_size, num_trees)``. Without attention, it is the
                average of the feature value and of the outputs of the
                previous trees of the same feature.
        """
        if previous.shape[1] == 0:
            return values
        # The weight of a previous tree is one if it uses the same feature, zero otherwise.
        gate = previous_selectors.transpose(0, 1) @ selector
        if self.key is None or self.query is None:
            total = selector.sum(dim=0) + gate.sum(dim=0)
            return (values + previous @ gate) / total
        scores = self.key.to(gate.dtype) @ self.query.to(gate.dtype)
        gate = gate * entmax15(torch.log(gate + 1e-6) + scores, dim=0)
        return values + previous @ gate

    def _select(self, temperature: torch.Tensor | None) -> torch.Tensor:
        r"""Compute the weight of each feature in each tree.

        Args:
            temperature: The temperature of the entmax, or ``None`` for
                the most likely feature of each tree.

        Returns:
            The weights, of shape ``(num_features, num_trees)``.
        """
        logits = self.logits.to(torch.promote_types(self.logits.dtype, torch.float32))
        if temperature is None:
            return functional.one_hot(logits.argmax(dim=0), logits.shape[0]).T.to(logits.dtype)
        return entmax15(logits / temperature, dim=0)

    @torch.no_grad()
    def _initialize(
        self, values: torch.Tensor, *, generator: torch.Generator | None = None
    ) -> None:
        r"""Set the thresholds and the scales of the splits.

        Args:
            values: The values read by the trees, of shape
                ``(num_samples, num_trees)``.
            generator: The random number generator of the quantiles.
        """
        ordered = values.sort(dim=0).values
        device = values.device if generator is None else generator.device
        positions = torch.rand(self.thresholds.shape, generator=generator, device=device)
        positions = positions.to(values.device)
        index = (positions * (len(values) - 1)).round().long()
        thresholds = ordered.gather(0, index.T).T
        distance = (values.unsqueeze(-1) - thresholds).abs().amax(dim=0)
        self.thresholds.copy_(thresholds)
        self.log_scales.copy_(torch.log(distance + 1e-6))

    def _respond(self, values: torch.Tensor) -> torch.Tensor:
        r"""Compute the outputs of the trees.

        Args:
            values: The values read by the trees, of shape
                ``(batch_size, num_trees)``.

        Returns:
            The outputs, of shape ``(batch_size, num_trees)``.
        """
        thresholds = self.thresholds.to(values.dtype)
        inverse_scales = torch.exp(-self.log_scales.to(values.dtype))
        scores = (values.unsqueeze(-1) - thresholds) * inverse_scales
        sides = entmoid15(torch.stack([-scores, scores], dim=-1))
        matches = torch.einsum("ntds,dls->ntdl", sides, self.codes.to(values.dtype))
        return torch.einsum("ntl,tl->nt", matches.prod(dim=2), self.responses.to(values.dtype))
