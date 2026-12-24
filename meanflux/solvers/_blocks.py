"""Run the iterations of a solver in blocks between two host reads.

An equilibrium solver reads its convergence flags on the host once every
`check_interval` iterations. The iterations between two reads form a block,
which has no Python branch on tensor values, so on a GPU a block can be
captured once as a CUDA graph and replayed with one launch.
`iterate_in_blocks` is the loop over the blocks, which `FixedPointSolver`,
`NewtonSolver` and every stage of `ErgodicSolver` share. The capture itself
is `meanflux.core._cuda_graphs.capture_block`.
"""

from collections.abc import Callable
from dataclasses import replace

import torch

from meanflux.core._cuda_graphs import capturable, capture_block
from meanflux.core.convergence import ConvergenceStatus

__all__ = ["iterate_in_blocks"]

_State = tuple[torch.Tensor, ...]


def iterate_in_blocks(
    step: Callable[..., _State],
    residual: Callable[..., torch.Tensor],
    start: Callable[[], tuple[_State, ConvergenceStatus]],
    *,
    max_iter: int,
    tol: float,
    check_interval: int,
    cuda_graph: bool,
    finished: Callable[..., torch.Tensor] | None = None,
) -> tuple[_State, ConvergenceStatus, int, bool]:
    """Iterate `step` until every element has finished or the budget is used.

    Each block of `check_interval` iterations is followed by a checkpoint,
    the only host read. With `cuda_graph` the first block runs eagerly, as
    the warm-up of a capture, the second full block is captured, and every
    later full block is a replay of that graph. A last block shorter than
    `check_interval` runs eagerly, and so does every block that a graph
    cannot hold (`capturable`).

    Args:
        step: One iteration, called as `step(*state, status)`. It returns
            the next state, with the converged elements frozen, in tensors
            that share no memory with each other.
        residual: Residual per element, called as `residual(*state)`.
        start: Returns the first state and its status. It is called here
            and not by the caller, so that no frame outside the loop keeps
            the tensors of the first state alive during the solve.
        max_iter: Number of iterations to run at most, at least 1.
        tol: Tolerance on the residual.
        check_interval: Number of iterations between two checkpoints.
        cuda_graph: Whether to capture and replay the full blocks.
        finished: Flag per element that needs no further iteration, called
            as `finished(*state, status)` at a checkpoint. By default the
            converged elements have finished.

    Returns:
        The last state, its status, the number of iterations run, and
        whether a checkpoint has shown that every element has finished.
    """
    state, status = start()
    graph: torch.cuda.CUDAGraph | None = None
    count, stopped = 0, False
    while count < max_iter and not stopped:
        length = min(check_interval, max_iter - count)
        full = length == check_interval
        if graph is None and full and count > 0 and cuda_graph and capturable(*state):
            graph = capture_block(
                step, residual, state, status, count=check_interval, tol=tol
            )
        if graph is not None and full:
            graph.replay()
        else:
            for _ in range(length):
                state = step(*state, status)
                status = status.update(residual(*state), tol=tol)
        count += length
        flags = status
        if finished is not None:
            flags = replace(status, converged=finished(*state, status))
        stopped = flags.should_stop(count - 1, check_interval=check_interval)
    return state, status, count, stopped
