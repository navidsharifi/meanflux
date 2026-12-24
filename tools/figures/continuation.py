r"""Data of the continuation figure.

The figure follows the stationary game of
`tests.instances.SATURATING_TARGET_GAME`, whose coupling cost is not
monotone, along a sequence of targets $\bar x$ of the Hamiltonian. The
sequence is one batch dimension of the problem, solved by
`meanflux.ContinuationSolver` around `meanflux.ErgodicSolver`, once from the
first target to the last and once in reverse. The same batch is also solved
without a guess, every target from the uniform density.

The figure records for every solve the mean of the stationary density and
the iterations at every target, and for the two passes the density itself.
The reference is the closed form of `tests.oracles`, that is the means of
the equilibria at every target, the two folds between which the game has
three of them, and the curve $\mu \mapsto \bar x(\mu)$ on which all
equilibria lie.
"""

from typing import Any

import torch

from meanflux import ContinuationSolver, ErgodicResult, ErgodicSolver
from meanflux.numerics import midpoint
from tests.instances import SATURATING_TARGET_GAME, saturating_target_problem
from tests.oracles import (
    saturating_target_at_mean,
    saturating_target_equilibria,
    saturating_target_folds,
)

__all__ = ["figure"]

_TARGETS = (-4.0, 4.0, 33)
"""First target, last target and number of targets of the sequence."""

_SIZE = 161
_TOL = 1e-11
_CURVE_POINTS = 201
_DIGITS = 5
_SHAPE = ("deviation_cost", "coupling_deviation_cost", "amplitude", "steepness")
"""Keywords of the game that the folds and the curve of equilibria depend on."""


def _rounded(values: list[float]) -> list[float]:
    return [round(value, _DIGITS) for value in values]


def _record(
    result: ErgodicResult, points: torch.Tensor, spacing: float
) -> dict[str, Any]:
    """Return the means and the iterations of a solve of every target."""
    mean = midpoint(points * result.density, spacing=spacing).squeeze(-1)
    return {
        "converged": bool(result.status.converged.all()),
        "mean": _rounded(mean.tolist()),
        "iterations": result.status.num_iterations.tolist(),
    }


def figure() -> dict[str, Any]:
    """Return the data of the continuation figure.

    Returns:
        The grid, the game, the targets, the folds, the means of the
        equilibria at every target and the curve of all equilibria in
        closed form, per pass its direction, the mean, the iterations and
        the density at every target, and the mean and the iterations of
        the solves without a guess.
    """
    lower, upper, count = _TARGETS
    targets = torch.linspace(lower, upper, count, dtype=torch.float64)
    problem = saturating_target_problem(targets.unsqueeze(-1), size=_SIZE)
    grid = problem.grid
    points = grid.points(dtype=torch.float64)
    solver = ErgodicSolver(tol=_TOL)
    passes = []
    for name, reverse in (("forward", False), ("reverse", True)):
        result = ContinuationSolver(solver, reverse=reverse).solve(problem)
        passes.append(
            {
                "name": name,
                "reverse": reverse,
                **_record(result, points, grid.spacing),
                "density": [_rounded(row) for row in result.density[:, 0].tolist()],
            }
        )
    roots = [
        [
            solution.mean
            for solution in saturating_target_equilibria(
                target=target, **SATURATING_TARGET_GAME
            )
        ]
        for target in targets.tolist()
    ]
    shape = {name: SATURATING_TARGET_GAME[name] for name in _SHAPE}
    means = torch.linspace(roots[0][0], roots[-1][-1], _CURVE_POINTS).tolist()
    return {
        "lower": grid.lower,
        "upper": grid.upper,
        "size": grid.size,
        "tol": _TOL,
        "game": dict(SATURATING_TARGET_GAME),
        "targets": _rounded(targets.tolist()),
        "folds": _rounded(list(saturating_target_folds(**shape))),
        "roots": [_rounded(row) for row in roots],
        "curve": {
            "mean": _rounded(means),
            "target": _rounded(
                [saturating_target_at_mean(mean, **shape) for mean in means]
            ),
        },
        "passes": passes,
        "cold": _record(solver.solve(problem), points, grid.spacing),
    }
