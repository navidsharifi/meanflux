"""Solve the scenarios of a finite-horizon problem a chunk at a time.

A solve holds several trajectories of every scenario at its peak, so a
large batch may not fit on the device at once. `solve_in_chunks` solves a
fixed number of scenarios at a time and keeps only the three output
trajectories of the whole batch, which `FixedPointSolver` and
`NewtonSolver` offer as `chunk_size`.
"""

from collections.abc import Callable

import torch

from meanflux.core.convergence import ConvergenceStatus
from meanflux.core.finite_horizon import FiniteHorizonProblem, FiniteHorizonResult
from meanflux.solvers._problem_adapter import _ProblemAdapter

__all__ = ["solve_in_chunks"]


def solve_in_chunks(
    solve: Callable[[FiniteHorizonProblem], FiniteHorizonResult],
    problem: FiniteHorizonProblem,
    chunk_size: int,
) -> FiniteHorizonResult:
    """Solve `chunk_size` scenarios of the flattened batch at a time.

    Each chunk is solved under `torch.func.functional_call` with the slices
    of the batched tensors of the problem, those of its Hamiltonian and
    coupling cost included, and is written into its slice of the outputs.
    The outputs are allocated from the first chunk, so they are batched as
    the chunks are under `torch.func.vmap`. The peak is the three outputs
    of the batch and the peak of `solve` on one chunk.

    Args:
        solve: Solve of every scenario of a problem at once, with a status
            per scenario.
        problem: The finite-horizon game to solve.
        chunk_size: Number of scenarios of a chunk, at least 1.

    Returns:
        The result of the whole batch, with the batch shape of `problem`.
    """
    batch_shape = problem.batch_shape
    scenarios = batch_shape.numel()
    tensors = problem._scenario_tensors()
    adapter = _ProblemAdapter(problem)
    outputs: list[torch.Tensor] = []
    statuses: list[ConvergenceStatus] = []
    for start in range(0, scenarios, chunk_size):
        chunk: FiniteHorizonResult = torch.func.functional_call(
            adapter,
            {
                f"problem.{name}": tensor[start : start + chunk_size]
                for name, tensor in tensors.items()
            },
            (solve,),
        )
        fields = (chunk.value, chunk.density, chunk.order_rate)
        if not outputs:
            outputs = [
                field.new_empty((scenarios, *field.shape[1:])) for field in fields
            ]
        for output, field in zip(outputs, fields, strict=True):
            output[start : start + chunk_size] = field
        statuses.append(chunk.status)
        # Freed before the next chunk is solved, not after.
        del chunk, fields
    value, density, order_rate = (
        output.reshape(*batch_shape, *output.shape[1:]) for output in outputs
    )
    return FiniteHorizonResult(
        value=value,
        density=density,
        order_rate=order_rate,
        status=ConvergenceStatus(
            converged=_concatenate(statuses, "converged", batch_shape),
            num_iterations=_concatenate(statuses, "num_iterations", batch_shape),
            residual=_concatenate(statuses, "residual", batch_shape),
        ),
    )


def _concatenate(
    statuses: list[ConvergenceStatus], name: str, batch_shape: torch.Size
) -> torch.Tensor:
    """Concatenate one field of the statuses of the chunks into the batch shape."""
    return torch.cat([getattr(status, name) for status in statuses]).reshape(
        batch_shape
    )
