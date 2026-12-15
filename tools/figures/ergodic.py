r"""Data of the long-horizon figure.

The figure solves the order-rate game of `tests.instances.CONGESTION`, with
`meanflux.LocalCouplingCost`, on horizons $T$ that double, each with
`meanflux.FixedPointSolver` at the same time step. Away from both ends of a
long horizon the density settles near one profile and the expected cost
grows at a fixed rate, the behaviour that the ergodic system of
`meanflux.ErgodicProblem` describes.

The reference is the solution of that ergodic system on the same grid, from
`meanflux.ErgodicSolver`: the stationary density $\bar m$ and the ergodic
constant $\lambda$. For every horizon the figure records the density at
every time point, its $L^1$ distance $h \sum_i |m_i(t) - \bar m_i|$ to the
stationary density, the expected cost $J(T) = h \sum_i u_i(0) \, m_i(0)$
of a firm drawn from the initial density, the average cost $J(T) / T$, and
the slope $(J(T) - J(T / 2)) / (T / 2)$ between consecutive horizons.
"""

from dataclasses import replace
from typing import Any

import torch

from meanflux import ErgodicSolver, FixedPointSolver
from meanflux.numerics import midpoint
from tests.instances import CONGESTION, Instance

__all__ = ["figure", "solve"]

_GAME = replace(CONGESTION, size=61, coupling=1.0)
_HORIZONS = (2.0, 4.0, 8.0, 16.0)
_STEPS_PER_UNIT = 5
_RELAXATION = 0.3
_TOL = 1e-9
_MAX_ITER = 200
_DIGITS = 4


def solve(game: Instance) -> dict[str, Any]:
    """Solve one horizon of the game.

    Args:
        game: The game, with its horizon and its number of time steps.

    Returns:
        The horizon, whether the solve converged, its iterations, the time
        points, the density at every time point (a tensor) and the
        expected cost $J(T)$ of a firm drawn from the initial density.
    """
    problem = game.problem()
    result = FixedPointSolver(
        relaxation=_RELAXATION, tol=_TOL, max_iter=_MAX_ITER
    ).solve(problem)
    density, value = result.density[0], result.value[0]
    cost = midpoint(value[0] * density[0], spacing=problem.grid.spacing)
    return {
        "horizon": game.horizon,
        "converged": bool(result.status.converged),
        "iterations": int(result.status.num_iterations),
        "times": game.time_grid.times(dtype=torch.float64).tolist(),
        "density": density,
        "cost": float(cost),
    }


def _rounded(values: list[float]) -> list[float]:
    return [round(value, _DIGITS) for value in values]


def figure() -> dict[str, Any]:
    """Return the data of the long-horizon figure.

    Returns:
        The grid, the options of the solver, the stationary density and the
        ergodic constant, and per horizon the density, its distance to the
        stationary density over time, the expected cost, the average cost
        and the slope of the cost.
    """
    runs = [
        solve(replace(_GAME, horizon=horizon, steps=int(_STEPS_PER_UNIT * horizon)))
        for horizon in _HORIZONS
    ]
    stationary = ErgodicSolver(tol=_TOL).solve(_GAME.ergodic_problem())
    reference = stationary.density[0]
    spacing = _GAME.grid.spacing
    previous: dict[str, Any] | None = None
    records = []
    for run in runs:
        distance = midpoint((run["density"] - reference).abs(), spacing=spacing)
        slope = None
        if previous is not None:
            slope = (run["cost"] - previous["cost"]) / (
                run["horizon"] - previous["horizon"]
            )
        records.append(
            {
                "horizon": run["horizon"],
                "converged": run["converged"],
                "iterations": run["iterations"],
                "times": _rounded(run["times"]),
                "density": [_rounded(row) for row in run["density"].tolist()],
                "distance": _rounded(distance.tolist()),
                "cost": round(run["cost"], _DIGITS),
                "cost_rate": round(run["cost"] / run["horizon"], _DIGITS),
                "cost_slope": None if slope is None else round(slope, _DIGITS),
            }
        )
        previous = run
    return {
        "lower": _GAME.grid.lower,
        "upper": _GAME.grid.upper,
        "size": _GAME.size,
        "congestion_cost": _GAME.coupling,
        "relaxation": _RELAXATION,
        "tol": _TOL,
        "reference": {
            "converged": bool(stationary.status.converged),
            "iterations": int(stationary.status.num_iterations),
            "density": _rounded(reference.tolist()),
            "ergodic_constant": round(float(stationary.ergodic_constant), _DIGITS),
        },
        "runs": records,
    }
