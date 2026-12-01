"""Type aliases for the fixtures in `conftest.py` files.

They live here because a test must not import a `conftest.py` module, which
pytest loads itself.
"""

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any

HostSyncCounter = Callable[[], AbstractContextManager[list[str]]]
"""Type of the `host_sync_counter` fixture."""

OperationCounter = Callable[[], AbstractContextManager[list[str]]]
"""Type of the `operation_counter` fixture."""

GuardedBenchmark = Callable[..., Any]
"""Type of the `guarded_benchmark` fixture."""
