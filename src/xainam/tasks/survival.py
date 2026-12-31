r"""Contain the tasks of the survival analysis with right-censored data.

The target of ``Cox`` and ``DiscreteTime`` is the pair
``(time, event)``, where ``event`` is ``1`` if the event happened at
``time`` and ``0`` if the sample is censored at ``time``. The target of
``CoxTime`` is the pair ``(group, case)`` of the rows built by
``sample_risk_sets``.
"""

from __future__ import annotations

__all__ = ["Cox", "CoxTime", "DiscreteTime"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite, validate_gt, validate_le

from xainam.data import kaplan_meier
from xainam.tasks.base import Task
from xainam.utils.validation import validate_positive_int

if TYPE_CHECKING:
    from torch import nn


class Cox(Task):
    r"""Implement the Cox proportional hazards model, trained with the
    negative log partial likelihood with the Breslow handling of ties.

    The output is the log relative hazard. The risk set of an event holds
    the rows of the batch with a time at least as large. The losses of
    the rows are scaled so that their mean is the average over the events
    of the batch, and they are zero for a batch without events. The
    likelihood does not depend on the intercept, which starts at zero.
    The rows are sorted by time, so the memory grows linearly with their
    number.

    Shape:
        - Outputs: ``(num_rows, 1)``.
        - Target: ``(num_rows, 2)``, the times and the events.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.tasks import Cox
        >>> target = torch.tensor([[1.0, 1.0], [2.0, 0.0]])
        >>> Cox().loss(torch.zeros(2, 1), target).mean()
        tensor(0.6931)

        ```
    """

    def __init__(self) -> None:
        super().__init__(1, target_width=2)

    def validate_target(self, target: torch.Tensor) -> None:
        r"""Validate the times and the events.

        Args:
            target: The times and the events.

        Raises:
            ValueError: if ``target`` does not have the shape
                ``(num_rows, 2)``, has a NaN or infinite value, or an
                event that is not ``0`` or ``1``.
        """
        super().validate_target(target)
        _validate_flags(target, name="events")

    def loss(self, outputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        self.validate_shapes(outputs, target)
        dtype = torch.promote_types(outputs.dtype, torch.float32)
        risk = outputs[:, 0].to(dtype)
        times, events = target[:, 0], target[:, 1].to(dtype)
        # The risk set of a row is a suffix of the rows sorted by time.
        order = times.argsort(stable=True)
        times = times[order].contiguous()
        totals = risk[order].flip(0).logcumsumexp(dim=0).flip(0)
        # The rows with the same time share the risk set of the first of them.
        log_totals = torch.zeros_like(risk).index_copy(
            0, order, totals[torch.searchsorted(times, times)]
        )
        values = (log_totals - risk) * events * (len(risk) / events.sum().clamp(min=1))
        return values.to(outputs.dtype)

    def residuals(self, outputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        r"""Raise, because a right-censored time has no residual.

        Args:
            outputs: The outputs of the model.
            target: The targets.

        Raises:
            TypeError: always.
        """
        msg = (
            f"The task {type(self).__qualname__} has no residual for outputs of shape "
            f"{tuple(outputs.shape)} and targets of shape {tuple(target.shape)}"
        )
        raise TypeError(msg)

    def predict(self, outputs: torch.Tensor) -> torch.Tensor:
        r"""Compute the relative hazards.

        Args:
            outputs: The outputs of the model.

        Returns:
            ``exp(outputs)``.
        """
        return outputs.exp()


class CoxTime(Task):
    r"""Implement the case-control approximation of the partial
    likelihood of the Cox-Time model, where the log relative hazard
    depends on time.

    The rows are those built by ``sample_risk_sets``, and the target says
    which group each row belongs to and whether it is the case of its
    group. So the order of the rows does not matter, but each group must
    be complete: one case and ``num_controls`` controls. The loss of a
    group is ``log(sum_j exp(h_j - h_case))``, where the sum includes the
    case (Kvamme et al., 2019). It is on the row of the case, scaled so
    that the mean over the rows is the mean over the groups.
    ``split_batches`` never splits a group.

    Args:
        num_controls: The number of controls of each case, as passed to
            ``sample_risk_sets``.

    Raises:
        TypeError: if ``num_controls`` is not an integer.
        ValueError: if ``num_controls`` is lower than 1.

    Shape:
        - Outputs: ``(num_groups * (1 + num_controls), 1)``.
        - Target: ``(num_groups * (1 + num_controls), 2)``, the group and
          the case flag of each row.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.tasks import CoxTime
        >>> target = torch.tensor([[0.0, 1.0], [0.0, 0.0]])
        >>> CoxTime().loss(torch.zeros(2, 1), target).mean()
        tensor(0.6931)

        ```
    """

    def __init__(self, *, num_controls: int = 1) -> None:
        super().__init__(1, target_width=2)
        validate_positive_int(num_controls, name="num_controls")
        self.num_controls = num_controls

    def extra_repr(self) -> str:
        return f"num_controls={self.num_controls}"

    def validate_target(self, target: torch.Tensor) -> None:
        r"""Validate the groups and the case flags.

        Args:
            target: The group and the case flag of each row.

        Raises:
            ValueError: if ``target`` does not have the shape
                ``(num_rows, 2)``, has a NaN or infinite value, or if a
                group does not have one case and ``num_controls``
                controls.
        """
        super().validate_target(target)
        _validate_flags(target, name="case flags")
        _validate_groups(target, 1 + self.num_controls)

    def loss(self, outputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        self.validate_shapes(outputs, target)
        dtype = torch.promote_types(outputs.dtype, torch.float32)
        size = 1 + self.num_controls
        order = _order_groups(target)
        groups = outputs.to(dtype)[order, 0].reshape(-1, size)
        values = (groups - groups[:, :1]).logsumexp(dim=1)
        # The case is the first row of its group.
        rows = torch.zeros_like(outputs[:, 0], dtype=dtype)
        rows = rows.index_copy(0, order[::size], values * size)
        return rows.to(outputs.dtype)

    def residuals(self, outputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        r"""Raise, because a right-censored time has no residual.

        Args:
            outputs: The outputs of the model.
            target: The targets.

        Raises:
            TypeError: always.
        """
        msg = (
            f"The task {type(self).__qualname__} has no residual for outputs of shape "
            f"{tuple(outputs.shape)} and targets of shape {tuple(target.shape)}"
        )
        raise TypeError(msg)

    def predict(self, outputs: torch.Tensor) -> torch.Tensor:
        r"""Compute the relative hazards.

        Args:
            outputs: The outputs of the model.

        Returns:
            ``exp(outputs)``.
        """
        return outputs.exp()

    def split_batches(
        self,
        target: torch.Tensor,
        batch_size: int,
        *,
        shuffle: bool = True,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, ...]:
        r"""Split the rows into batches of complete groups.

        Args:
            target: The group and the case flag of each row.
            batch_size: The number of rows of a batch. A batch holds as
                many complete groups as fit in it, and at least one, so
                it is larger than ``batch_size`` if a group is.
            shuffle: Whether to shuffle the groups. Without it, the
                groups are in the order of their identifiers.
            generator: The CPU generator of the shuffling.

        Returns:
            The indices of the rows of each batch, on the CPU, the rows
                of a group one after the other with the case first.

        Raises:
            TypeError: if ``batch_size`` is not an integer.
            ValueError: if ``batch_size`` is lower than 1, or if the
                groups are not valid.
        """
        validate_positive_int(batch_size, name="batch_size")
        self.validate_target(target)
        size = 1 + self.num_controls
        groups = _order_groups(target.cpu()).reshape(-1, size)
        if shuffle:
            groups = groups[torch.randperm(len(groups), generator=generator)]
        return tuple(batch.flatten() for batch in groups.split(max(batch_size // size, 1)))


class DiscreteTime(Task):
    r"""Implement the prediction of the cumulative distribution of the
    event time at several evaluation times, trained with the Brier score
    with inverse probability of censoring weighting.

    The model has one output per evaluation time ``t_k``, whose sigmoid
    ``p_k`` is the probability of an event before ``t_k`` (Van Ness et
    al., 2024). A row still at risk at ``t_k`` is penalized by
    ``p_k**2 / G(t_k)``, a row with an event before ``t_k`` by
    ``(1 - p_k)**2 / G(time)``, and a row censored before ``t_k`` is left
    out. ``G`` is the probability not to be censored, estimated with
    Kaplan-Meier. The loss of a row is the mean over the evaluation
    times.

    ``initialize`` sets the evaluation times, at quantiles of the event
    times, and ``G`` from the training targets; ``fit`` calls it. Two
    evaluation times are equal when many events have the same time. The
    number of outputs does not depend on the data.

    Args:
        num_eval_times: The number of evaluation times.
        min_probability: The smallest value of ``G``, which bounds the
            weights.

    Raises:
        TypeError: if ``num_eval_times`` is not an integer.
        ValueError: if ``num_eval_times`` is lower than 1, or if
            ``min_probability`` is not in ``(0, 1]``.

    Shape:
        - Outputs: ``(num_rows, num_eval_times)``.
        - Target: ``(num_rows, 2)``, the times and the events.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.tasks import DiscreteTime
        >>> task = DiscreteTime(num_eval_times=3)
        >>> target = torch.tensor([[1.0, 1.0], [2.0, 1.0], [3.0, 1.0], [4.0, 1.0]])
        >>> task.initialize(target)
        tensor([0., 0., 0.])
        >>> task.eval_times
        tensor([1.7500, 2.5000, 3.2500])

        ```
    """

    def __init__(self, num_eval_times: int = 10, *, min_probability: float = 1e-3) -> None:
        validate_positive_int(num_eval_times, name="num_eval_times")
        validate_finite(min_probability, name="min_probability")
        validate_gt(min_probability, 0.0, name="min_probability")
        validate_le(min_probability, 1.0, name="min_probability")
        super().__init__(num_eval_times, target_width=2)
        self.min_probability = float(min_probability)
        self.register_buffer("eval_times", torch.zeros(num_eval_times))
        # Their size is the number of distinct times of the training data.
        self.register_buffer("censor_times", torch.zeros(0))
        self.register_buffer("censor_survival", torch.zeros(0))
        self.eval_times: torch.Tensor
        self.censor_times: torch.Tensor
        self.censor_survival: torch.Tensor
        self.register_load_state_dict_pre_hook(_resize_censoring)

    def extra_repr(self) -> str:
        return f"num_eval_times={self.num_outputs}, min_probability={self.min_probability}"

    @property
    def initialized(self) -> bool:
        return self.censor_times.numel() > 0

    def validate_target(self, target: torch.Tensor) -> None:
        r"""Validate the times and the events.

        Args:
            target: The times and the events.

        Raises:
            ValueError: if ``target`` does not have the shape
                ``(num_rows, 2)``, has a NaN or infinite value, or an
                event that is not ``0`` or ``1``.
        """
        super().validate_target(target)
        _validate_flags(target, name="events")

    def initialize(self, target: torch.Tensor) -> torch.Tensor:
        r"""Set the evaluation times and the censoring distribution.

        Args:
            target: The times and the events of the training data.

        Returns:
            Zeros, the initial intercept.

        Raises:
            ValueError: if the targets are invalid or have no event.
        """
        self.validate_target(target)
        times, events = target[:, 0].detach().cpu(), target[:, 1].detach().cpu()
        censor_times, censor_survival = kaplan_meier(times, 1 - events.long())
        # ``censor_times`` has the dtype of the times, promoted to at least ``float32``.
        event_times = times.to(censor_times.dtype)[events == 1]
        if len(event_times) == 0:
            msg = "Expected at least one event"
            raise ValueError(msg)
        levels = torch.arange(1, self.num_outputs + 1, dtype=event_times.dtype)
        eval_times = torch.quantile(event_times, levels / (self.num_outputs + 1))
        # The probability before the first time is one.
        survival = torch.cat([censor_survival.new_ones(1), censor_survival])
        self.eval_times = eval_times.to(self.eval_times)
        self.censor_times = censor_times.to(self.censor_times)
        self.censor_survival = survival.to(self.censor_survival)
        return torch.zeros(self.num_outputs, device=target.device)

    def compute_censoring_survival(self, times: torch.Tensor) -> torch.Tensor:
        r"""Compute the probability not to be censored at some times.

        Args:
            times: The times.

        Returns:
            The probabilities, at least ``min_probability``, with the
                shape of ``times``.

        Raises:
            RuntimeError: if the task is not initialized.
        """
        # A check of the shape of a buffer, which does not break the graph.
        if not self.initialized:
            msg = "The task is not initialized: call initialize with the training targets"
            raise RuntimeError(msg)
        index = torch.searchsorted(self.censor_times, times.contiguous(), right=True)
        return self.censor_survival[index].clamp(min=self.min_probability)

    def loss(self, outputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        self.validate_shapes(outputs, target)
        times = target[:, :1].to(self.censor_times.dtype)
        events = target[:, 1:] == 1
        probability = outputs.sigmoid()
        at_risk = times > self.eval_times
        happened = ~at_risk & events
        weights_at_risk = self.compute_censoring_survival(self.eval_times)
        weights_happened = self.compute_censoring_survival(times)
        errors = torch.where(at_risk, probability.square() / weights_at_risk, 0.0) + torch.where(
            happened, (1 - probability).square() / weights_happened, 0.0
        )
        return errors.mean(dim=1).to(outputs.dtype)

    def residuals(self, outputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        r"""Raise, because a right-censored time has no residual.

        Args:
            outputs: The outputs of the model.
            target: The targets.

        Raises:
            TypeError: always.
        """
        msg = (
            f"The task {type(self).__qualname__} has no residual for outputs of shape "
            f"{tuple(outputs.shape)} and targets of shape {tuple(target.shape)}"
        )
        raise TypeError(msg)

    def predict(self, outputs: torch.Tensor) -> torch.Tensor:
        r"""Compute the probability of an event before each evaluation
        time.

        Args:
            outputs: The outputs of the model.

        Returns:
            ``sigmoid(outputs)``.
        """
        return outputs.sigmoid()


def _resize_censoring(
    module: nn.Module, state_dict: dict[str, torch.Tensor], prefix: str, *_args: object
) -> None:
    r"""Resize the censoring distribution of a ``DiscreteTime`` task to
    the one that is loaded.

    Args:
        module: The task.
        state_dict: The state to load.
        prefix: The prefix of the keys of the task.
        _args: The other arguments of the hook, which are not used.
    """
    for name in ("censor_times", "censor_survival"):
        value = state_dict.get(f"{prefix}{name}")
        if value is not None:
            setattr(module, name, module.get_buffer(name).new_empty(value.shape))


def _validate_flags(target: torch.Tensor, *, name: str) -> None:
    r"""Validate the flags of the second column of survival targets.

    Args:
        target: The targets, of shape ``(num_rows, 2)``.
        name: The name of the flags, used in the error message.

    Raises:
        ValueError: if a flag is not ``0`` or ``1``.
    """
    flags = target[:, 1]
    if not ((flags == 0) | (flags == 1)).all():
        msg = f"Expected {name} equal to 0 or 1"
        raise ValueError(msg)


def _validate_groups(target: torch.Tensor, size: int) -> None:
    r"""Validate that each group has the same number of rows and one
    case.

    Args:
        target: The group and the case flag of each row.
        size: The number of rows of a group.

    Raises:
        ValueError: if a group does not have ``size`` rows with one case.
    """
    _, group, counts = target[:, 0].unique(return_inverse=True, return_counts=True)
    num_cases = torch.zeros_like(counts).index_add(0, group, (target[:, 1] == 1).long())
    if not ((counts == size).all() and (num_cases == 1).all()):
        msg = f"Expected groups of {size} rows with one case each"
        raise ValueError(msg)


def _order_groups(target: torch.Tensor) -> torch.Tensor:
    r"""Compute the order of the rows that puts the groups one after the
    other, the case first.

    It reads no value in Python, so it compiles. The groups are not
    checked: see ``_validate_groups``.

    Args:
        target: The group and the case flag of each row, of shape
            ``(num_rows, 2)``.

    Returns:
        The indices of the rows, of shape ``(num_rows,)``.
    """
    cases_first = torch.argsort((target[:, 1] == 0).long(), stable=True)
    return cases_first[torch.argsort(target[cases_first, 0], stable=True)]
