r"""Data of the tridiagonal-solver figure.

The figure shows how parallel cyclic reduction decouples a tridiagonal
system. After $k$ levels, row $i$ is coupled only to the rows $i \pm 2^k$,
so the system splits into $2^k$ interleaved subsystems that the Thomas
algorithm solves in $\lceil n / 2^k \rceil$ sequential steps. The coupling
pattern is read from the buffers of `solve_tridiagonal` itself, and the
cost of each choice of $k$ is counted while the solver runs.
"""

from typing import Any

import torch

from meanflux.numerics.tridiagonal import (
    _LOWER,
    _UPPER,
    _normalized_rows,
    _reduce,
    _solve,
)
from tools.operations import OperationRecorder

__all__ = ["cost", "coupling", "figure"]

# The system drawn as a matrix, and the workload whose cost is counted: the
# benchmark shape of one implicit time step of a network solve.
_PATTERN_SIZE = 16
_COST_SYSTEMS, _COST_SIZE = 192, 401


def _system(
    systems: int, size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return a random batch of systems that are diagonally dominant by rows."""
    generator = torch.Generator().manual_seed(0)
    shape = (systems, size)
    lower = 2.0 * torch.rand(shape, generator=generator, dtype=torch.float64) - 1.0
    upper = 2.0 * torch.rand(shape, generator=generator, dtype=torch.float64) - 1.0
    diagonal = lower.abs() + upper.abs() + 1.5
    rhs = torch.randn(shape, generator=generator, dtype=torch.float64)
    return lower, diagonal, upper, rhs


def coupling(size: int, levels: int) -> list[list[int]]:
    r"""Return the off-diagonal couplings of a system after `levels` levels.

    Args:
        size: Number of unknowns $n$.
        levels: Number of reduction levels, at most $\lceil \log_2 n \rceil$.

    Returns:
        The pairs `[row, column]` of the nonzero off-diagonal entries of the
        reduced matrix, ordered by row.
    """
    lower, diagonal, upper, rhs = _system(1, size)
    border = (1 << levels) >> 1
    rows = diagonal.new_zeros((3, size + 2 * border, 1))
    scratch = diagonal.new_empty((size, 1))
    _normalized_rows(lower, diagonal, upper, rhs, rows, scratch, border)
    reduced = _reduce(rows, scratch, border, levels)[:, border : border + size, 0]
    stride = 1 << levels
    pairs = []
    for row in range(size):
        if row - stride >= 0 and bool(reduced[_LOWER, row] != 0):
            pairs.append([row, row - stride])
        if row + stride < size and bool(reduced[_UPPER, row] != 0):
            pairs.append([row, row + stride])
    return pairs


def cost(systems: int, size: int, levels: int) -> dict[str, int]:
    """Count the work of one solve with a fixed number of reduction levels.

    Args:
        systems: Number of systems in the batch.
        size: Number of unknowns of each system.
        levels: Number of reduction levels.

    Returns:
        The number of tensor operations, each of which launches at least
        one kernel on a GPU, the number of elements they write, and the
        number of sequential steps of the Thomas phase.
    """
    system = _system(systems, size)
    with OperationRecorder() as recorder:
        _solve(*system, levels=levels)
    full = (size - 1).bit_length()
    steps = 0 if levels == full else -(-size // (1 << levels))
    return {
        "levels": levels,
        "operations": len(recorder.names),
        "elements": recorder.elements,
        "steps": steps,
    }


def figure() -> dict[str, Any]:
    """Return the data of the tridiagonal-solver figure.

    Returns:
        The size and the couplings of the drawn system at every number of
        levels, and the cost of the benchmark workload at every number of
        levels.
    """
    full = (_PATTERN_SIZE - 1).bit_length()
    cost_levels = (_COST_SIZE - 1).bit_length()
    return {
        "size": _PATTERN_SIZE,
        "patterns": [coupling(_PATTERN_SIZE, levels) for levels in range(full + 1)],
        "cost": {
            "systems": _COST_SYSTEMS,
            "size": _COST_SIZE,
            "levels": [
                cost(_COST_SYSTEMS, _COST_SIZE, levels)
                for levels in range(cost_levels + 1)
            ],
        },
    }
