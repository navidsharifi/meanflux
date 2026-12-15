r"""Data of the coupling figure.

The figure shows the Gaussian equilibrium of the mean-target
linear-quadratic game, `meanflux.LinearQuadraticHamiltonian` with
`meanflux.MeanTargetCouplingCost`, for several weights $\theta$ of the
mean in the target. It is the closed form of `tests.oracles`, the
reference the solvers are tested against, and needs no solver. For each
$\theta$ it records the mean and the standard deviation of the inventory
over time, and the stationary mean
$h \bar x / (h + \kappa (1 - \theta))$ that the mean approaches away from
the horizon.

A second figure solves the order-rate game of `tests.instances.CONGESTION`
with `meanflux.LocalCouplingCost` at several congestion costs $\lambda$, in
one batched solve of `meanflux.FixedPointSolver`. It records the density at
every time point and the stockout probability $\pi(t)$ below zero inventory
of `meanflux.numerics.lower_partial_moment`.
"""

import math
from dataclasses import replace
from typing import Any

import torch

from meanflux import FixedPointSolver
from meanflux.numerics import lower_partial_moment
from tests.instances import CONGESTION, MEAN_TARGET_GAME, batched_problem
from tests.oracles import linear_quadratic_equilibrium

__all__ = ["congestion", "figure", "run"]

_GAME = {key: value for key, value in MEAN_TARGET_GAME.items() if key != "mean_weight"}
_HORIZON = 4.0
_STEPS = 80
_MEAN_WEIGHTS = (-1.0, 0.0, 0.5, 1.0)
_DIGITS = 4
_CONGESTION_GAME = replace(CONGESTION, size=81, steps=20)
_CONGESTION_COSTS = (0.0, 1.0, 2.0, 4.0)
_RELAXATION = 0.5
_TOL = 1e-10
_MAX_ITER = 200


def run(mean_weight: float) -> dict[str, Any]:
    r"""Return the mean and the deviation of the equilibrium for one $\theta$.

    Args:
        mean_weight: Weight $\theta$ of the mean in the target.

    Returns:
        $\theta$, the mean and the standard deviation at every time point,
        the stationary mean, and whether the coupling is monotone.
    """
    solution = linear_quadratic_equilibrium(
        horizon=_HORIZON, steps=_STEPS, mean_weight=mean_weight, **_GAME
    )
    h, kappa = _GAME["deviation_cost"], _GAME["coupling_deviation_cost"]
    return {
        "mean_weight": mean_weight,
        "mean": [round(value, _DIGITS) for value in solution.mean.tolist()],
        "deviation": [
            round(math.sqrt(value), _DIGITS) for value in solution.variance.tolist()
        ],
        "stationary_mean": round(
            h * _GAME["target"] / (h + kappa * (1.0 - mean_weight)), _DIGITS
        ),
        "monotone": kappa * mean_weight <= 0.0,
    }


def congestion() -> dict[str, Any]:
    r"""Solve the order-rate game with a local coupling at several costs.

    Returns:
        The grid, the time points, the options of the solver, and per
        congestion cost $\lambda$ whether the solve converged, its
        iterations, the density at every time point and the stockout
        probability over time.
    """
    game = _CONGESTION_GAME
    problem = batched_problem(
        [replace(game, coupling=cost) for cost in _CONGESTION_COSTS]
    )
    result = FixedPointSolver(
        relaxation=_RELAXATION, tol=_TOL, max_iter=_MAX_ITER
    ).solve(problem)
    density = result.density[:, 0]
    stockout = lower_partial_moment(density, 0.0, grid=problem.grid)
    status = result.status
    return {
        "lower": game.grid.lower,
        "upper": game.grid.upper,
        "size": game.size,
        "times": [
            round(value, _DIGITS)
            for value in game.time_grid.times(dtype=torch.float64).tolist()
        ],
        "relaxation": _RELAXATION,
        "tol": _TOL,
        "runs": [
            {
                "congestion_cost": cost,
                "converged": converged,
                "iterations": iterations,
                "density": [[round(v, _DIGITS) for v in row] for row in rows],
                "stockout": [round(value, _DIGITS) for value in probability],
            }
            for cost, converged, iterations, rows, probability in zip(
                _CONGESTION_COSTS,
                status.converged.tolist(),
                status.num_iterations.tolist(),
                density.tolist(),
                stockout.tolist(),
                strict=True,
            )
        ],
    }


def figure() -> dict[str, Any]:
    """Return the data of the coupling figure.

    Returns:
        The time points, the coefficients of the game, one run per weight
        of the mean, and the solves with a local coupling (`congestion`).
    """
    return {
        "times": [
            round(_HORIZON * step / _STEPS, _DIGITS) for step in range(_STEPS + 1)
        ],
        "game": dict(_GAME),
        "runs": [run(mean_weight) for mean_weight in _MEAN_WEIGHTS],
        "congestion": congestion(),
    }
