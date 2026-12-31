r"""Contain functions to prepare right-censored survival data.

A sample has the time at which its follow-up stops and an indicator of
the event: ``1`` if the event happened at that time, ``0`` if the sample
is censored.
"""

from __future__ import annotations

__all__ = ["kaplan_meier", "sample_risk_sets"]

import torch

from xainam.utils.missing import validate_features
from xainam.utils.validation import validate_positive_int


def kaplan_meier(times: torch.Tensor, events: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Compute the Kaplan-Meier estimator of the survival function.

    Pass ``1 - events`` to estimate the distribution of the censoring
    times.

    Args:
        times: The times, of shape ``(num_samples,)``.
        events: The event indicators, ``0`` or ``1``, of the same shape.

    Returns:
        The distinct times, increasing, and the probability to survive
            after each of them, both of shape ``(num_times,)`` on the CPU,
            in the dtype of ``times`` promoted to at least ``float32``.

    Raises:
        ValueError: if ``times`` and ``events`` are not one-dimensional
            with the same size and at least one sample, if a time is NaN,
            or if an event is not ``0`` or ``1``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.data import kaplan_meier
        >>> times, survival = kaplan_meier(
        ...     torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.tensor([1, 0, 1, 1])
        ... )
        >>> survival
        tensor([0.7500, 0.7500, 0.3750, 0.0000])

        ```
    """
    _validate_outcomes(times, events)
    times = times.detach().cpu()
    times = times.to(torch.promote_types(times.dtype, torch.float32))
    events = events.detach().cpu().to(times.dtype)
    unique, inverse, counts = times.unique(return_inverse=True, return_counts=True)
    num_events = torch.zeros_like(unique).index_add(0, inverse, events)
    at_risk = len(times) - counts.cumsum(dim=0) + counts
    return unique, torch.cumprod(1.0 - num_events / at_risk, dim=0)


def sample_risk_sets(
    features: torch.Tensor,
    times: torch.Tensor,
    events: torch.Tensor,
    *,
    num_controls: int = 1,
    generator: torch.Generator | None = None,
    missing: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    r"""Build the inputs and targets of the case-control approximation of the
    Cox-Time partial likelihood.

    For each sample with an event, the case, ``num_controls`` other
    samples still at risk are drawn with replacement. All the rows of a
    group have the time of the case, appended as a last column. The case
    is its own control if no other sample is at risk. The memory grows
    linearly with the number of samples.

    Args:
        features: The features, of shape
            ``(num_samples, num_features)``, with NaN at the missing
            values.
        times: The times, of shape ``(num_samples,)``.
        events: The event indicators, ``0`` or ``1``, of shape
            ``(num_samples,)``.
        num_controls: The number of controls of each case.
        generator: The random number generator, on the CPU.
        missing: The mask of the missing values of ``features``, of the
            same shape and type ``bool``, where ``True`` means missing.
            ``None`` marks no value.

    Returns:
        The rows, their target and their mask. The rows are the groups one after the
            other, the case first, of shape
            ``(num_events * (1 + num_controls), num_features + 1)``: the
            input of a ``TimeNAM``. They have the dtype of ``features``.
            The target, of shape
            ``(num_events * (1 + num_controls), 2)`` and dtype
            ``int64``, holds the group of each row and ``1`` for the
            case, ``0`` for a control: the target of the ``CoxTime`` task. The
            rows and the target may be shuffled together. The mask of the
            rows, of their shape, marks no time. It is ``None`` if
            ``missing`` is ``None``.

    Raises:
        TypeError: if ``num_controls`` is not an integer, or if
            ``features`` is not floating point.
        ValueError: if ``num_controls`` is lower than 1, if ``features``
            is not two-dimensional with one row per time, has an infinite
            value or is not NaN exactly where ``missing`` marks a value,
            or if ``times`` and ``events`` are invalid.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.data import sample_risk_sets
        >>> features = torch.tensor([[0.1], [0.2], [0.3]])
        >>> times = torch.tensor([3.0, 1.0, 2.0])
        >>> events = torch.tensor([0, 1, 0])
        >>> rows, target, _ = sample_risk_sets(features, times, events, num_controls=2)
        >>> rows.shape
        torch.Size([3, 2])
        >>> target
        tensor([[0, 1],
                [0, 0],
                [0, 0]])
        >>> missing = torch.tensor([[False], [True], [False]])
        >>> features = features.masked_fill(missing, torch.nan)
        >>> rows, target, mask = sample_risk_sets(features, times, events, missing=missing)
        >>> mask[0]
        tensor([ True, False])

        ```
    """
    validate_positive_int(num_controls, name="num_controls")
    _validate_outcomes(times, events)
    if features.ndim != 2 or features.shape[0] != times.shape[0]:
        msg = (
            f"Expected features of shape ({times.shape[0]}, num_features) "
            f"but received {tuple(features.shape)}"
        )
        raise ValueError(msg)
    validate_features(features, missing)
    cases = events.detach().cpu().nonzero().flatten()
    groups = _draw_controls(times.detach().cpu(), cases, num_controls, generator=generator)
    rows = torch.cat([cases.unsqueeze(1), groups], dim=1).flatten().to(features.device)
    case_times = times[cases.to(times.device)].repeat_interleave(1 + num_controls)
    inputs = torch.cat([features[rows], case_times.to(features).unsqueeze(1)], dim=1)
    size = 1 + num_controls
    group = torch.arange(len(cases), device=features.device).repeat_interleave(size)
    case = (torch.arange(len(rows), device=features.device) % size == 0).long()
    mask = None
    if missing is not None:
        times_mask = missing.new_zeros((len(rows), 1))
        mask = torch.cat([missing[rows.to(missing.device)], times_mask], dim=1).to(inputs.device)
    return inputs, torch.stack([group, case], dim=1), mask


def _draw_controls(
    times: torch.Tensor,
    cases: torch.Tensor,
    num_controls: int,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Draw the controls of each case, uniformly and with replacement
    among the other samples at risk, in memory linear in the number of
    samples.

    Args:
        times: The times, of shape ``(num_samples,)``, on the CPU.
        cases: The indices of the cases, on the CPU.
        num_controls: The number of controls of each case.
        generator: The random number generator, on the CPU.

    Returns:
        The indices of the controls, of shape
            ``(len(cases), num_controls)``. A case with no other sample at
            risk is its own control.
    """
    # The risk set of a case is a suffix of the samples sorted by time.
    sorted_times, order = times.sort(stable=True)
    ranks = torch.empty_like(order)
    ranks[order] = torch.arange(len(order))
    ranks = ranks[cases].unsqueeze(1)
    starts = torch.searchsorted(sorted_times.contiguous(), times[cases].contiguous()).unsqueeze(1)
    others = len(times) - starts - 1
    draws = torch.rand(len(cases), num_controls, generator=generator, dtype=torch.float64)
    positions = starts + torch.minimum((draws * others).long(), (others - 1).clamp(min=0))
    # Skip the case itself.
    positions += (positions >= ranks).long()
    return order[torch.where(others > 0, positions, ranks)]


def _validate_outcomes(times: torch.Tensor, events: torch.Tensor) -> None:
    r"""Validate the outcomes of survival data.

    Args:
        times: The times.
        events: The event indicators.

    Raises:
        ValueError: if ``times`` and ``events`` are not one-dimensional
            with the same size and at least one sample, if a time is NaN,
            or if an event is not ``0`` or ``1``.
    """
    if times.ndim != 1 or times.shape != events.shape or times.shape[0] == 0:
        msg = (
            "Expected times and events of the same shape (num_samples >= 1,) "
            f"but received {tuple(times.shape)} and {tuple(events.shape)}"
        )
        raise ValueError(msg)
    if torch.isnan(times).any():
        msg = "Expected times without NaN"
        raise ValueError(msg)
    if not ((events == 0) | (events == 1)).all():
        msg = "Expected events equal to 0 or 1"
        raise ValueError(msg)
