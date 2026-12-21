"""Record the tensor operations, host syncs and memory of a block of PyTorch code.

A GPU solve of a few hundred systems is bound by the number of kernels it
launches, and every operation that computes something launches at least
one. A conversion of a tensor to a Python value makes the host wait for the
device. Both counts are fixed by the shapes and by the algorithm that a
routine picks for the device, which a wall-clock time is not. The one
routine that picks is `meanflux.numerics.solve_tridiagonal`, whose number
of reduction levels follows the number of systems and of CPU threads or
GPU multiprocessors. The test suite pins the counts
(`operation_counter` and `host_sync_counter` in `tests/conftest.py`), and
`tools.figures` reports them on the site. `MemoryRecorder` measures the
peak memory of the tensors that a block allocates on any device, the CPU
runners of CI included.
"""

import weakref
from collections.abc import Callable
from contextlib import ExitStack
from types import TracebackType
from typing import Any, Self
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

__all__ = [
    "HOST_CONVERSIONS",
    "HostSyncRecorder",
    "MemoryRecorder",
    "OperationRecorder",
]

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


def _wrapped_number(number: complex) -> torch.Tensor:
    """Return the zero-dimensional tensor of a Python number, as PyTorch wraps it.

    PyTorch 2.2 hands a dispatch mode the Python number of a scalar operand
    in the forward-mode derivative of `mul` and `div`, where the operator
    `aten.alias` expects the tensor that wraps it. A wrapped number is a
    double, a long or a complex double, and as a zero-dimensional tensor it
    does not change the dtype of a result with dimensions.
    """
    if isinstance(number, bool):
        dtype = torch.bool
    elif isinstance(number, int):
        dtype = torch.int64
    elif isinstance(number, float):
        dtype = torch.float64
    else:
        dtype = torch.complex128
    return torch.tensor(number, dtype=dtype)


def _run(func: Any, args: tuple[Any, ...], kwargs: dict[str, Any] | None) -> Any:
    """Run an operator with the arguments that a dispatch mode received.

    Both recorders call it, so both run inside forward-mode products on
    every supported PyTorch release (see `_wrapped_number`).
    """
    if func is torch.ops.aten.alias.default and not isinstance(args[0], torch.Tensor):
        args = (_wrapped_number(args[0]), *args[1:])
    return func(*args, **(kwargs or {}))


class OperationRecorder(TorchDispatchMode):
    """Record every tensor operation that computes something.

    An operation that only returns a view of its input, such as a slice,
    launches no kernel and is left out. So is one that returns no tensor,
    such as the promotion of two dtypes, and an operator of the `prims`
    namespace. PyTorch up to 2.15 routes the arithmetic of a forward-mode
    product with a zero tangent through `prims.add` and `prims.mul`, which
    only call the operators that do the work, and PyTorch 2.16 calls those
    directly. Leaving the wrappers out gives one count on every release.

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
        result = _run(func, args, kwargs)
        returns = func._schema.returns
        is_view = any(
            value.alias_info is not None and not value.alias_info.is_write
            for value in returns
        )
        makes_tensor = any("Tensor" in str(value.type) for value in returns)
        if makes_tensor and not is_view and func.namespace != "prims":
            self.names.append(func.name())
            outputs = result if isinstance(result, (tuple, list)) else (result,)
            self.elements += sum(
                output.numel() for output in outputs if isinstance(output, torch.Tensor)
            )
        return result


class MemoryRecorder(TorchDispatchMode):
    """Record the memory of the tensors that the operations of a block allocate.

    Every output of an operation that aliases none of its inputs, by the
    schema of the operator, is a new allocation. Its storage counts as live
    until the last tensor that the recorder saw on it is freed, so views and
    in-place writes keep it alive and allocate nothing. The two attributes follow
    `torch.cuda.memory_allocated` and `torch.cuda.max_memory_allocated`,
    without the rounding of the caching allocator, and give the same peak
    on every device. Tensors created before the block are not counted, and
    neither are temporaries inside a single operator, such as the cuBLAS
    workspace that `torch.bmm` takes on a CUDA device for the time of the
    call (8.5 MB, measured with PyTorch 2.15).

    The recorder also runs inside the transforms of `torch.func`, where it
    sees the plain tensors under the wrappers of a transform. In forward
    mode the tangent of a constant is an efficient zero tensor, which has
    a shape and no memory, and is left out.

    Attributes:
        memory_allocated: Bytes of the recorded storages still alive. A
            tensor that leaves the block is released when it is freed,
            after the block as well.
        max_memory_allocated: Largest value that `memory_allocated` took
            inside the block, in bytes.

    Example:
        >>> import torch
        >>> from tools.operations import MemoryRecorder
        >>> x = torch.ones(1000, dtype=torch.float64)
        >>> with MemoryRecorder() as memory:
        ...     y = (x + 1.0)[1:].mul_(2.0)
        ...     del y
        ...     z = x * 3.0
        >>> memory.max_memory_allocated, memory.memory_allocated
        (8000, 8000)
    """

    def __init__(self) -> None:
        """Start with no recorded allocation."""
        super().__init__()  # type: ignore[no-untyped-call]
        self.memory_allocated = 0
        self.max_memory_allocated = 0
        self._owners: dict[int, int] = {}
        self._sizes: dict[int, int] = {}

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        """Run `func` and record the storages of its outputs."""
        result = _run(func, args, kwargs)
        aliases = any(value.alias_info is not None for value in func._schema.returns)
        for output in tree_leaves(result):
            if not isinstance(output, torch.Tensor) or output._is_zerotensor():
                continue
            address = output.untyped_storage().data_ptr()
            if address == 0 or (aliases and address not in self._owners):
                continue
            if address not in self._owners:
                size = output.untyped_storage().nbytes()
                self._owners[address] = 0
                self._sizes[address] = size
                self.memory_allocated += size
                self.max_memory_allocated = max(
                    self.max_memory_allocated, self.memory_allocated
                )
            self._owners[address] += 1
            weakref.finalize(output, self._release, address)
        return result

    def _release(self, address: int) -> None:
        """Forget one tensor on a storage, and the storage with its last tensor."""
        self._owners[address] -= 1
        if self._owners[address] == 0:
            del self._owners[address]
            self.memory_allocated -= self._sizes.pop(address)
