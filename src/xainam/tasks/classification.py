r"""Contain the classification tasks."""

from __future__ import annotations

__all__ = ["Binary", "Multiclass"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_ge, validate_int
from torch.nn import functional

from xainam.metrics import accuracy
from xainam.tasks.base import Task
from xainam.utils.validation import validate_class_indices

if TYPE_CHECKING:
    from collections.abc import Callable

# The smallest frequency of a label, so the initial intercept is finite.
_MIN_FREQUENCY = 1e-6


class Binary(Task):
    r"""Implement the binary classification of one or several labels,
    trained with the cross entropy.

    The outputs are logits. With several labels, they are not exclusive.
    The intercept starts at the logit of the frequency of each label.

    Args:
        num_labels: The number of labels.

    Raises:
        TypeError: if ``num_labels`` is not an integer.
        ValueError: if ``num_labels`` is lower than 1.

    Shape:
        - Outputs: ``(num_rows, num_labels)``.
        - Target: ``(num_rows, num_labels)``, labels or probabilities in
          ``[0, 1]``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.tasks import Binary
        >>> Binary().predict(torch.zeros(2, 1))
        tensor([[0.5000],
                [0.5000]])

        ```
    """

    def __init__(self, num_labels: int = 1) -> None:
        super().__init__(num_labels, target_width=num_labels)

    def validate_target(self, target: torch.Tensor) -> None:
        r"""Validate that the targets are labels or probabilities.

        Args:
            target: The targets.

        Raises:
            ValueError: if ``target`` does not have the shape
                ``(num_rows, num_labels)`` or has a value not in
                ``[0, 1]``.
        """
        super().validate_target(target)
        if ((target < 0) | (target > 1)).any():
            msg = "Expected targets in [0, 1]"
            raise ValueError(msg)

    def initialize(self, target: torch.Tensor) -> torch.Tensor:
        frequency = target.to(torch.get_default_dtype()).mean(dim=0)
        return torch.logit(frequency.clamp(_MIN_FREQUENCY, 1.0 - _MIN_FREQUENCY))

    def loss(self, outputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        self.validate_shapes(outputs, target)
        return functional.binary_cross_entropy_with_logits(
            outputs, target.to(outputs.dtype), reduction="none"
        ).mean(dim=1)

    def predict(self, outputs: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(outputs)

    def metrics(self) -> dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]:
        return {"accuracy": accuracy}

    def curvature(self, outputs: torch.Tensor) -> torch.Tensor:
        r"""Compute the curvature of the cross entropy with logits.

        Args:
            outputs: The outputs of the model.

        Returns:
            ``p * (1 - p)`` with ``p = sigmoid(outputs)``.
        """
        probability = torch.sigmoid(outputs)
        return probability * (1.0 - probability)


class Multiclass(Task):
    r"""Implement the classification with several exclusive classes,
    trained with the cross entropy.

    The outputs are logits, one per class. The targets are the indices of
    the classes, as ``TableData.from_frame`` gives them. The intercept starts at
    the logarithm of the frequency of each class.

    Args:
        num_classes: The number of classes.

    Raises:
        TypeError: if ``num_classes`` is not an integer.
        ValueError: if ``num_classes`` is lower than 2.

    Shape:
        - Outputs: ``(num_rows, num_classes)``.
        - Target: ``(num_rows, 1)``, the indices of the classes.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.tasks import Multiclass
        >>> task = Multiclass(3)
        >>> task.loss(torch.zeros(2, 3), torch.tensor([[0.0], [2.0]]))
        tensor([1.0986, 1.0986])

        ```
    """

    def __init__(self, num_classes: int) -> None:
        validate_int(num_classes, name="num_classes")
        validate_ge(num_classes, 2, name="num_classes")
        super().__init__(num_classes, target_width=1)

    def validate_target(self, target: torch.Tensor) -> None:
        r"""Validate that the targets are class indices.

        Args:
            target: The targets.

        Raises:
            ValueError: if ``target`` does not have the shape
                ``(num_rows, 1)`` or has a value that is not an integer
                in ``[0, num_classes)``.
        """
        super().validate_target(target)
        validate_class_indices(target, self.num_outputs)

    def initialize(self, target: torch.Tensor) -> torch.Tensor:
        counts = functional.one_hot(target[:, 0].long(), self.num_outputs).sum(dim=0)
        frequency = counts.to(torch.get_default_dtype()) / len(target)
        return frequency.clamp(min=_MIN_FREQUENCY).log()

    def loss(self, outputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        self.validate_shapes(outputs, target)
        return functional.cross_entropy(outputs, target[:, 0].long(), reduction="none")

    def predict(self, outputs: torch.Tensor) -> torch.Tensor:
        return torch.softmax(outputs, dim=1)

    def metrics(self) -> dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]:
        return {"accuracy": accuracy}

    def residuals(self, outputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        r"""Compute the difference between the one-hot classes and the
        probabilities.

        Args:
            outputs: The outputs of the model.
            target: The indices of the classes.

        Returns:
            The residuals, of shape ``(num_rows, num_classes)``.

        Raises:
            ValueError: if the shapes are wrong (see
                ``validate_shapes``).
        """
        self.validate_shapes(outputs, target)
        labels = functional.one_hot(target[:, 0].long(), self.num_outputs)
        return labels.to(outputs.dtype) - self.predict(outputs)
