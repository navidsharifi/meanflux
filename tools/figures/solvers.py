r"""Data of the solver figure.

The figure shows `meanflux.FixedPointSolver` on the mean-target game of the
coupling figure, over the horizon 2. For each relaxation $\omega$ one
batched solve covers every weight $\theta$ of the mean, and the figure
records how many iterations each scenario needed to bring the residual of
the discrete system below $10^{-10}$, or that it did not within the budget.
For each $\theta$ it also records the mean inventory of the solved density
next to the mean of the closed form of `tests.oracles`.
"""

from typing import Any

import torch

from meanflux import (
    FiniteHorizonProblem,
    FixedPointSolver,
    Grid,
    LinearQuadraticHamiltonian,
    MeanTargetCouplingCost,
    TimeGrid,
)
from meanflux.numerics import midpoint
from tests.oracles import linear_quadratic_equilibrium

__all__ = ["column", "figure"]

_GAME: dict[str, Any] = {
    "ordering_cost": 1.0,
    "deviation_cost": 1.0,
    "target": 2.0,
    "coupling_deviation_cost": 2.0,
    "demand": 0.5,
    "volatility": 0.6,
    "initial_mean": 0.0,
    "initial_variance": 0.49,
}
_GRID = Grid(lower=-6.0, upper=8.0, size=57)
_TIME_GRID = TimeGrid(horizon=2.0, steps=10)
_MEAN_WEIGHTS = (-2.0, -1.0, 0.0, 0.5, 1.0)
_RELAXATIONS = (1.0, 0.75, 0.5)
_MAX_ITER = 60
_TOL = 1e-10
_NEWTON_ITERATIONS = 8
_DIGITS = 4


def _problem() -> FiniteHorizonProblem:
    """Return the game with one scenario per weight of the mean."""
    points = _GRID.points(dtype=torch.float64)
    density = torch.exp(
        -0.5 * (points - _GAME["initial_mean"]) ** 2 / _GAME["initial_variance"]
    )
    weights = torch.tensor(_MEAN_WEIGHTS, dtype=torch.float64)[:, None]
    return FiniteHorizonProblem(
        hamiltonian=LinearQuadraticHamiltonian(
            _GAME["ordering_cost"],
            _GAME["deviation_cost"],
            _GAME["target"],
            dtype=torch.float64,
        ),
        grid=_GRID,
        time_grid=_TIME_GRID,
        demand=_GAME["demand"],
        volatility=_GAME["volatility"],
        initial_density=density / midpoint(density, spacing=_GRID.spacing),
        coupling_cost=MeanTargetCouplingCost(
            _GAME["coupling_deviation_cost"], weights, dtype=torch.float64
        ),
    )


def column(relaxation: float) -> dict[str, Any]:
    r"""Solve every scenario with one relaxation.

    Args:
        relaxation: Relaxation $\omega$ of the solver.

    Returns:
        $\omega$, and per weight of the mean whether the solve converged,
        its number of iterations, its final residual and the mean
        inventory at every time point.
    """
    result = FixedPointSolver(
        relaxation=relaxation,
        max_iter=_MAX_ITER,
        tol=_TOL,
        newton_iterations=_NEWTON_ITERATIONS,
    ).solve(_problem())
    points = _GRID.points(dtype=torch.float64)
    mean = midpoint(points * result.density[:, 0], spacing=_GRID.spacing)
    status = result.status
    return {
        "relaxation": relaxation,
        "converged": status.converged.tolist(),
        "iterations": status.num_iterations.tolist(),
        "residual": [float(f"{value:.2e}") for value in status.residual.tolist()],
        "mean": [[round(value, _DIGITS) for value in row] for row in mean.tolist()],
    }


def figure() -> dict[str, Any]:
    """Return the data of the solver figure.

    Returns:
        The time points, the weights of the mean, the options of the solver,
        one column per relaxation, and the exact mean per weight.
    """
    exact = [
        linear_quadratic_equilibrium(
            horizon=_TIME_GRID.horizon,
            steps=_TIME_GRID.steps,
            mean_weight=weight,
            **_GAME,
        ).mean.tolist()
        for weight in _MEAN_WEIGHTS
    ]
    return {
        "times": [
            round(value, _DIGITS)
            for value in _TIME_GRID.times(dtype=torch.float64).tolist()
        ],
        "mean_weights": list(_MEAN_WEIGHTS),
        "tol": _TOL,
        "max_iter": _MAX_ITER,
        "columns": [column(relaxation) for relaxation in _RELAXATIONS],
        "exact_mean": [[round(value, _DIGITS) for value in row] for row in exact],
    }
