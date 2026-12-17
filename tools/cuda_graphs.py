"""Capture work in a CUDA graph, and run eager work as if it were captured.

A solve of MeanFlux on a GPU launches thousands of small kernels, and a
captured CUDA graph replays all of them with one launch. Every solve with a
fixed number of iterations reads nothing on the host, so it can be captured
(PyTorch notes on CUDA semantics, section "CUDA Graphs"). The tests pin that
property, the benchmarks time the replays, and `tools.tridiagonal_levels`
tunes the level rule of captured solves with this module.

The tridiagonal solver picks fewer reduction levels when it is captured
(`meanflux.numerics.solve_tridiagonal`), so a replay rounds differently from
an eager call. `as_if_captured` makes the eager call take the same choices,
which makes the two equal bit for bit. `GraphSpy` counts the captures and
the replays of a solver that captures its own graphs.
"""

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Any, TypeVar
from unittest.mock import patch

import torch

if TYPE_CHECKING:
    import pytest

__all__ = ["GraphSpy", "as_if_captured", "capture"]

_OutputT = TypeVar("_OutputT")


def capture(call: Callable[[], _OutputT]) -> tuple[torch.cuda.CUDAGraph, _OutputT]:
    """Capture `call` in a CUDA graph.

    The call runs three times on a side stream first, as PyTorch asks before
    a capture, so that lazy initialisation happens outside the graph. A
    replay writes into the tensors that the captured call returned, and reads
    the tensors it read, so new inputs are copied into those in place.

    Args:
        call: Work on the current CUDA device that reads nothing on the host.

    Returns:
        The graph and the output of the captured call.
    """
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = call()
    return graph, output


def as_if_captured() -> AbstractContextManager[Any]:
    """Return a context in which eager work takes its choices for a capture.

    Inside it, `torch.cuda.is_current_stream_capturing` returns true, which
    is how MeanFlux asks whether it is being captured.
    """
    return patch.object(torch.cuda, "is_current_stream_capturing", return_value=True)


class GraphSpy:
    """Count the captures and replays of CUDA graphs, and the device syncs.

    Args:
        monkeypatch: The fixture of the test, which restores `torch.cuda`
            when the test ends.

    Attributes:
        captures: Number of calls of `torch.cuda.CUDAGraph.capture_begin`.
        replays: Number of calls of `torch.cuda.CUDAGraph.replay`.
        synchronizations: Number of calls of `torch.cuda.synchronize`.
    """

    def __init__(self, monkeypatch: "pytest.MonkeyPatch") -> None:
        """Wrap the counted calls of `torch.cuda`."""
        self.captures = self.replays = self.synchronizations = 0
        capture_begin = torch.cuda.CUDAGraph.capture_begin
        replay = torch.cuda.CUDAGraph.replay
        synchronize = torch.cuda.synchronize

        def counted_capture(
            graph: torch.cuda.CUDAGraph, *args: Any, **kwargs: Any
        ) -> Any:
            self.captures += 1
            return capture_begin(graph, *args, **kwargs)

        def counted_replay(graph: torch.cuda.CUDAGraph) -> Any:
            self.replays += 1
            return replay(graph)

        def counted_synchronize(*args: Any, **kwargs: Any) -> Any:
            self.synchronizations += 1
            return synchronize(*args, **kwargs)

        monkeypatch.setattr(torch.cuda.CUDAGraph, "capture_begin", counted_capture)
        monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", counted_replay)
        monkeypatch.setattr(torch.cuda, "synchronize", counted_synchronize)
