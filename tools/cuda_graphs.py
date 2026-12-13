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
which makes the two equal bit for bit.
"""

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any, TypeVar
from unittest.mock import patch

import torch

__all__ = ["as_if_captured", "capture"]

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
