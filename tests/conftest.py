"""Shared pytest fixtures for the MeanFlux test suite."""

import os
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

import pytest
import torch
from hypothesis import settings
from torch.utils._python_dispatch import TorchDispatchMode

from tests.fixture_types import HostSyncCounter, OperationCounter

# Converting a tensor to a Python value blocks until the device has produced
# that value. These are the conversions a solver loop can reach.
HOST_CONVERSIONS = ("__bool__", "__int__", "__float__", "__index__", "item", "tolist")

FLOAT_DTYPES = (torch.float32, torch.float64)

HALF_DTYPES = (torch.bfloat16, torch.float16)

# Property-based tests run small tensor solves whose first call pays the
# one-off kernel warm-up of PyTorch, so a per-example deadline would report
# that latency as flakiness. The `thorough` profile is for an occasional deep
# local search, selected with `HYPOTHESIS_PROFILE=thorough`.
settings.register_profile("meanflux", deadline=None, print_blob=True)
settings.register_profile(
    "thorough", parent=settings.get_profile("meanflux"), max_examples=2000
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "meanflux"))


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip tests marked `gpu` on machines without a CUDA device."""
    if torch.cuda.is_available():
        return
    skip_gpu = pytest.mark.skip(reason="no CUDA device available")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip_gpu)


@pytest.fixture(
    params=FLOAT_DTYPES, ids=lambda dtype: str(dtype).removeprefix("torch.")
)
def dtype(request: pytest.FixtureRequest) -> torch.dtype:
    """Iterate over the floating-point dtypes MeanFlux preserves end to end.

    Returns:
        One of `torch.float32` or `torch.float64`.
    """
    parameter: torch.dtype = request.param
    return parameter


@pytest.fixture(params=HALF_DTYPES, ids=lambda dtype: str(dtype).removeprefix("torch."))
def half_dtype(request: pytest.FixtureRequest) -> torch.dtype:
    """Iterate over the half-precision dtypes MeanFlux solves in float32.

    Returns:
        One of `torch.bfloat16` or `torch.float16`.
    """
    parameter: torch.dtype = request.param
    return parameter


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def device(request: pytest.FixtureRequest) -> torch.device:
    """Iterate over the devices every tensor routine must run on.

    The CUDA case carries the `gpu` marker, so it is skipped on machines
    without a CUDA device and can be selected with `-m gpu`.

    Returns:
        The CPU device, then the CUDA device.
    """
    return torch.device(request.param)


@pytest.fixture
def host_sync_counter() -> HostSyncCounter:
    """Return a context manager that records tensor-to-host conversions.

    Counting the conversions gives an exact count of the host
    synchronisations a routine issues, and it works on the CPU as well, so
    the budgets hold on every CI runner. On a CUDA device the stricter check
    is `torch.cuda.set_sync_debug_mode("error")`, which also catches
    synchronisations inside PyTorch operators.

    Returns:
        A context manager that yields a list, extended with the name of
        each conversion performed inside the block.
    """

    @contextmanager
    def counter() -> Iterator[list[str]]:
        syncs: list[str] = []

        def counting(name: str, original: Callable[..., Any]) -> Callable[..., Any]:
            def wrapper(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
                syncs.append(name)
                return original(tensor, *args, **kwargs)

            return wrapper

        with ExitStack() as stack:
            for name in HOST_CONVERSIONS:
                original = getattr(torch.Tensor, name)
                stack.enter_context(
                    patch.object(torch.Tensor, name, counting(name, original))
                )
            yield syncs

    return counter


class _OperationRecorder(TorchDispatchMode):
    """Record the name of every tensor operation that computes something.

    An operation that only returns a view of its input, such as a slice,
    launches no kernel and is left out. So is one that returns no tensor,
    such as the promotion of two dtypes.
    """

    def __init__(self) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        self.names: list[str] = []

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        returns = func._schema.returns
        is_view = any(
            value.alias_info is not None and not value.alias_info.is_write
            for value in returns
        )
        makes_tensor = any("Tensor" in str(value.type) for value in returns)
        if makes_tensor and not is_view:
            self.names.append(func.name())
        return func(*args, **(kwargs or {}))


@pytest.fixture
def operation_counter() -> OperationCounter:
    """Return a context manager that records the tensor operations of a block.

    On a GPU each recorded operation launches at least one kernel, and for
    small problems the launches dominate the run time. The count depends on
    shapes only, so a test can pin it on any machine, which a wall-clock
    time cannot do.

    Returns:
        A context manager that yields a list, extended with the name of
        each operation performed inside the block, views excluded.
    """

    @contextmanager
    def counter() -> Iterator[list[str]]:
        with _OperationRecorder() as recorder:
            yield recorder.names

    return counter
