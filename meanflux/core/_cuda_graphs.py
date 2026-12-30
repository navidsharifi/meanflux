"""Capture of the iterations of a solver in a CUDA graph.

A solver that stops on its tolerance reads its convergence flags on the
host after every block of `check_interval` iterations. Between two reads a
block has no Python branch on tensor values, so on a GPU it can be captured
once as a CUDA graph and replayed with one launch (PyTorch notes on CUDA
semantics, section "CUDA Graphs"). The solvers share the capture here, so
that the order of the in-place writes, which sets the memory of a block, is
written once.
"""

from collections.abc import Callable
from inspect import signature

import torch

from meanflux.core._transforms import transform_active
from meanflux.core.convergence import ConvergenceStatus

__all__ = ["capturable", "capture_block"]

_State = tuple[torch.Tensor, ...]


def capturable(*state: torch.Tensor) -> bool:
    """Tell from metadata whether iterations on `state` can be captured.

    A graph replays kernels only, so it is not used off a CUDA device, when
    autograd records the iterations, or when a `torch.func` transform wraps
    them.

    Args:
        *state: Tensors that the iterations read and write.

    Returns:
        Whether every tensor is on a CUDA device and none requires a
        gradient, outside any `torch.func` transform.
    """
    return (
        all(tensor.is_cuda and not tensor.requires_grad for tensor in state)
        and not transform_active()
    )


def _solver_graph() -> torch.cuda.CUDAGraph:
    """Create a graph for a deterministic solver block."""
    # PyTorch can reserve seed and offset tensors before capture. They
    # overlap the peak of the step even when no random numbers are drawn.
    if "num_rng_states" in signature(torch.cuda.CUDAGraph).parameters:
        return torch.cuda.CUDAGraph(num_rng_states=0)
    return torch.cuda.CUDAGraph()


def capture_block(
    step: Callable[..., _State],
    residual: Callable[..., torch.Tensor],
    state: _State,
    status: ConvergenceStatus,
    *,
    count: int,
    tol: float,
) -> torch.cuda.CUDAGraph:
    """Capture `count` iterations that update `state` and `status` in place.

    The tensors of the state and the three fields of the status must each be
    the output of an eager iteration, so that no two of them share memory
    and those iterations warmed up every kernel of the block. Each captured
    iteration writes the next state into the state before the residual, so
    that the old state is not alive next to the new one, and then the next
    status. The capture runs no work, so the state is unchanged on return,
    and every replay advances it by one block. The caller follows every
    replay with a checkpoint, which waits for it, so the graph and its
    memory pool are released after their last use.

    Args:
        step: One iteration, called as `step(*state, status)`. It returns
            the next state, with the converged scenarios frozen.
        residual: Residual per scenario, called as `residual(*state)`.
        state: Tensors of the iteration, on a CUDA device.
        status: Status of the iteration at `state`.
        count: Number of iterations in the block.
        tol: Tolerance on the residual.

    Returns:
        The graph of the block.
    """
    fields = ("converged", "num_iterations", "residual")
    graph = _solver_graph()
    with torch.cuda.graph(graph):
        for _ in range(count):
            next_state = step(*state, status)
            for tensor, next_tensor in zip(state, next_state, strict=True):
                tensor.copy_(next_tensor)
            del next_state, next_tensor
            updated = status.update(residual(*state), tol=tol)
            for name in fields:
                getattr(status, name).copy_(getattr(updated, name))
            del updated
    return graph
