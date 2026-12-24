r"""Data of the boundary density figure.

Both ends of a grid reflect, so a grid that is too short keeps the density
at an end, and the solve still converges with mass one.
`meanflux.FiniteHorizonResult.relative_boundary_density` shows it, the
density at both ends divided by its largest value at every time point. The
figure solves two games with `meanflux.NewtonSolver` on a grid that
truncates the density and on a longer grid with the same spacing.

- In the first game the backlog cost is low, so the firms order less than
  the demand and the density moves down until it reaches the lower end.
- The second game is `tests.instances.UPPER_END`, whose density stays next
  to the upper end from the start.

Per grid the figure records the density, the ratio at both ends and whether
`validate=True` warned, and per game the $L^1$ distance between the
densities of the two grids at every time point.
"""

import warnings
from dataclasses import replace
from typing import Any

import torch

from meanflux import FiniteHorizonProblem, FiniteHorizonResult, Grid, NewtonSolver
from meanflux.core._truncation import _BOUNDARY_RATIO
from tests.instances import CONGESTION, UPPER_END, Instance

__all__ = ["figure"]

_GAMES: tuple[tuple[str, Instance, tuple[int, int]], ...] = (
    (
        "demand above the orders",
        replace(
            CONGESTION,
            name="lower_end",
            costs=(1.0, 0.5, 0.5),
            demand=2.0,
            coupling=None,
            horizon=4.0,
            steps=24,
        ),
        (20, 0),
    ),
    ("target at the upper end", UPPER_END, (0, 10)),
)
"""Label, game, and the cells that the longer grid adds at its two ends."""

_TOL = 1e-9
_DIGITS = 5


def _significant(value: float) -> float:
    """Return `value` with three significant digits, for a logarithmic axis."""
    return float(f"{value:.3g}")


def _extended(instance: Instance, cells: tuple[int, int]) -> FiniteHorizonProblem:
    """Return the problem of `instance` with cells added at both ends of its grid.

    The initial density is zero on the added cells.
    """
    problem = instance.problem()
    grid, (below, above) = problem.grid, cells
    return FiniteHorizonProblem(
        hamiltonian=problem.hamiltonian,
        grid=Grid(
            lower=grid.lower - below * grid.spacing,
            upper=grid.upper + above * grid.spacing,
            size=grid.size + below + above,
        ),
        time_grid=problem.time_grid,
        demand=problem.demand,
        volatility=problem.volatility,
        initial_density=torch.nn.functional.pad(problem.initial_density, cells),
        coupling_cost=problem.coupling_cost,
    )


def _solve(problem: FiniteHorizonProblem) -> tuple[FiniteHorizonResult, bool]:
    """Return the equilibrium, and whether the solver reported a truncated density."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = NewtonSolver(tol=_TOL, validate=True).solve(problem)
    return result, any("truncates" in str(item.message) for item in caught)


def _record(problem: FiniteHorizonProblem) -> tuple[dict[str, Any], torch.Tensor]:
    """Return the data of one grid and the density, shape `(Nt + 1, Nx)`."""
    result, warned = _solve(problem)
    density = result.density[0]
    ratios = result.relative_boundary_density()[0]
    grid = problem.grid
    return {
        "lower": round(grid.lower, _DIGITS),
        "upper": round(grid.upper, _DIGITS),
        "size": grid.size,
        "converged": bool(result.status.converged),
        "warned": warned,
        "ratio": {
            end: [_significant(value) for value in ratios[:, index].tolist()]
            for index, end in enumerate(("lower", "upper"))
        },
        "density": [
            [round(value, _DIGITS) for value in row] for row in density.tolist()
        ],
    }, density


def _game(label: str, instance: Instance, cells: tuple[int, int]) -> dict[str, Any]:
    """Return the data of one game on its own grid and on the longer one."""
    short, short_density = _record(instance.problem())
    long, long_density = _record(_extended(instance, cells))
    difference = torch.nn.functional.pad(short_density, cells) - long_density
    distance = instance.grid.spacing * difference.abs().sum(dim=-1)
    times = instance.time_grid.times(dtype=torch.float64)
    return {
        "label": label,
        "times": [round(value, _DIGITS) for value in times.tolist()],
        "grids": [short, long],
        "distance": [_significant(value) for value in distance.tolist()],
    }


def figure() -> dict[str, Any]:
    """Return the data of the boundary density figure.

    Returns:
        The bound that `validate=True` accepts, and per game its label, the
        time points, the short and the long grid with the density and the
        ratio at both ends, and the distance between the two densities.
    """
    return {"bound": _BOUNDARY_RATIO, "games": [_game(*game) for game in _GAMES]}
