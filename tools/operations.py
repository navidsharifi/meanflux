"""Record the tensor operations that a block of PyTorch code performs.

A GPU solve of a few hundred systems is bound by the number of kernels it
launches, and every operation that computes something launches at least
one. The count depends on shapes only, so it is the same on every machine,
which a wall-clock time is not. The test suite pins counts with it
(`operation_counter` in `tests/conftest.py`), and `tools.figures` plots
them.
"""

from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode

__all__ = ["OperationRecorder"]


class OperationRecorder(TorchDispatchMode):
    """Record every tensor operation that computes something.

    An operation that only returns a view of its input, such as a slice,
    launches no kernel and is left out. So is one that returns no tensor,
    such as the promotion of two dtypes.

    Attributes:
        names: Name of each recorded operation, in the order of execution.
        elements: Total number of elements written by the recorded
            operations, a measure of their arithmetic work.

    Example:
        >>> import torch
        >>> from tools.operations import OperationRecorder
        >>> x = torch.ones(3)
        >>> with OperationRecorder() as recorder:
        ...     y = (x + 1.0)[1:].mul_(2.0)
        >>> recorder.names
        ['aten::add.Tensor', 'aten::mul_.Tensor']
        >>> recorder.elements
        5
    """

    def __init__(self) -> None:
        """Start with no recorded operation."""
        super().__init__()  # type: ignore[no-untyped-call]
        self.names: list[str] = []
        self.elements = 0

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        """Run `func` and record it when it writes a tensor that is not a view."""
        result = func(*args, **(kwargs or {}))
        returns = func._schema.returns
        is_view = any(
            value.alias_info is not None and not value.alias_info.is_write
            for value in returns
        )
        makes_tensor = any("Tensor" in str(value.type) for value in returns)
        if makes_tensor and not is_view:
            self.names.append(func.name())
            outputs = result if isinstance(result, (tuple, list)) else (result,)
            self.elements += sum(
                output.numel() for output in outputs if isinstance(output, torch.Tensor)
            )
        return result
