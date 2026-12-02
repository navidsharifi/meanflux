"""Record the tensor operations and host syncs of a block of PyTorch code.

A GPU solve of a few hundred systems is bound by the number of kernels it
launches, and every operation that computes something launches at least
one. A conversion of a tensor to a Python value makes the host wait for the
device. Both counts depend on shapes only, so they are the same on every
machine, which a wall-clock time is not. The test suite pins them
(`operation_counter` and `host_sync_counter` in `tests/conftest.py`), and
`tools.figures` reports them on the site.
"""

from collections.abc import Callable
from contextlib import ExitStack
from types import TracebackType
from typing import Any, Self
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

__all__ = ["HOST_CONVERSIONS", "HostSyncRecorder", "OperationRecorder"]

HOST_CONVERSIONS = ("__bool__", "__int__", "__float__", "__index__", "item", "tolist")
"""Conversions of a tensor to a Python value that a solver loop can reach.

Each one blocks until the device has produced the value.
"""


class HostSyncRecorder:
    """Record every conversion of a tensor to a Python value in a block.

    Counting the conversions gives the exact number of host
    synchronisations of a routine, and it works on the CPU as well, so a
    budget holds on every machine. On a CUDA device the stricter check is
    `torch.cuda.set_sync_debug_mode("error")`, which also catches
    synchronisations inside PyTorch operators.

    Attributes:
        names: Name of each conversion, in the order they happened.

    Example:
        >>> import torch
        >>> from tools.operations import HostSyncRecorder
        >>> x = torch.ones(3)
        >>> with HostSyncRecorder() as recorder:
        ...     y = 2.0 * x
        ...     flag = bool(y.sum() > 1.0)
        >>> recorder.names
        ['__bool__']
    """

    def __init__(self) -> None:
        """Start with no recorded conversion."""
        self.names: list[str] = []
        self._stack = ExitStack()

    def __enter__(self) -> Self:
        """Patch every conversion of `HOST_CONVERSIONS` to record its name."""
        for name in HOST_CONVERSIONS:
            original = getattr(torch.Tensor, name)
            self._stack.enter_context(
                patch.object(torch.Tensor, name, self._recording(name, original))
            )
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Restore the original conversions."""
        self._stack.close()

    def _recording(self, name: str, original: Callable[..., Any]) -> Callable[..., Any]:
        """Wrap `original` so that each call appends `name` to `names`."""

        def wrapper(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            self.names.append(name)
            return original(tensor, *args, **kwargs)

        return wrapper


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
