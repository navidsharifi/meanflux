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

A second figure refines the grid of the mean-target game of
`tests.instances.MEAN_TARGET` at the weight $\theta = -1$ and records the
largest errors of `meanflux.ErgodicSolver` against the closed form of
`tests.oracles`, whose stationary density is that of an Ornstein-Uhlenbeck
process, with the observed order between successive grids, the error of
the mass and the smallest density.

A third figure solves the four nodes of `tests.instances.NEWSVENDOR_NODES`
without a coupling cost for several pairs of holding and backlog costs, and
compares their stationary stockout probabilities $P(X < 0)$ with the
newsvendor ratio $h / (h + b)$ of `tests.oracles`, with the largest error
per node on grids that halve the spacing.
"""

from dataclasses import replace
from typing import Any

import torch

from meanflux import (
    ErgodicProblem,
    ErgodicSolver,
    FixedPointSolver,
    MeanTargetCouplingCost,
)
from meanflux.numerics import lower_partial_moment, midpoint
from tests.instances import (
    CONGESTION,
    ERGODIC_MEAN_TARGET_GAME,
    MEAN_TARGET,
    NEWSVENDOR_NODES,
    Instance,
    newsvendor_problem,
)
from tests.oracles import (
    ErgodicLinearQuadraticEquilibrium,
    ergodic_linear_quadratic_equilibrium,
    newsvendor_stockout_probability,
)
from tools.figures.solvers import observed_orders

__all__ = ["convergence", "figure", "newsvendor", "solve"]

_GAME = replace(CONGESTION, size=61, coupling=1.0)
_HORIZONS = (2.0, 4.0, 8.0, 16.0)
_STEPS_PER_UNIT = 5
_RELAXATION = 0.3
_TOL = 1e-9
_MAX_ITER = 200
_DIGITS = 4
_MEAN_WEIGHT = -1.0
_SIZES = (101, 201, 401, 801)
_CONVERGENCE_TOL = 1e-11
# Quantities that converge at first order. The mean converges faster and
# is reported on its own.
_FIRST_ORDER = ("value", "order_rate", "ergodic_constant", "variance", "density")
# Critical ratios 0.05, 0.1, 0.25, 0.4, 0.5, 0.6 and 0.75.
_COST_PAIRS = (
    (0.1, 1.9),
    (0.2, 1.8),
    (0.5, 1.5),
    (0.8, 1.2),
    (1.0, 1.0),
    (1.2, 0.8),
    (1.5, 0.5),
)
_NEWSVENDOR_SIZE = 145
_NEWSVENDOR_SIZES = (73, 145, 289, 577)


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


def _solution() -> ErgodicLinearQuadraticEquilibrium:
    """Return the closed form of the game of the convergence figure."""
    return ergodic_linear_quadratic_equilibrium(
        **{**ERGODIC_MEAN_TARGET_GAME, "mean_weight": _MEAN_WEIGHT}
    )


def _refinement(size: int) -> dict[str, Any]:
    """Solve the mean-target game on one grid and compare it with the closed form."""
    game = replace(MEAN_TARGET, size=size)
    grid = game.grid
    base = game.ergodic_problem()
    problem = ErgodicProblem(
        hamiltonian=base.hamiltonian,
        grid=grid,
        demand=base.demand,
        volatility=base.volatility,
        coupling_cost=MeanTargetCouplingCost(
            ERGODIC_MEAN_TARGET_GAME["coupling_deviation_cost"],
            _MEAN_WEIGHT,
            dtype=torch.float64,
        ),
    )
    result = ErgodicSolver(tol=_CONVERGENCE_TOL).solve(problem)
    errors = _solution().errors(
        result.value[0],
        result.density[0],
        result.order_rate[0],
        result.ergodic_constant[0],
        points=grid.points(dtype=torch.float64),
        spacing=grid.spacing,
    )
    mass = midpoint(result.density[0], spacing=grid.spacing)
    return {
        "size": size,
        "spacing": grid.spacing,
        "converged": bool(result.status.converged),
        "iterations": int(result.status.num_iterations),
        "errors": {name: float(f"{errors[name]:.3e}") for name in _FIRST_ORDER},
        "mean_error": float(f"{errors['mean']:.1e}"),
        "mass_error": float(f"{abs(float(mass) - 1.0):.1e}"),
        "min_density": float(f"{float(result.density.min()):.1e}"),
    }


def convergence() -> dict[str, Any]:
    r"""Measure the errors against the closed form under grid refinement.

    Returns:
        The interval of the grid, the weight $\theta$, the closed-form mean
        and standard deviation of the stationary density, one row per grid,
        and per quantity the observed orders between successive grids.
    """
    rows = [_refinement(size) for size in _SIZES]
    solution = _solution()
    grid = MEAN_TARGET.grid
    return {
        "lower": grid.lower,
        "upper": grid.upper,
        "mean_weight": _MEAN_WEIGHT,
        "mean": round(solution.mean, _DIGITS),
        "deviation": round(solution.variance**0.5, _DIGITS),
        "rows": rows,
        "orders": observed_orders(rows),
    }


def _stockouts(size: int) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Solve the newsvendor nodes for every cost pair on one grid.

    Returns:
        The stationary densities, shape `(pairs, nodes, size)`, the
        stockout probabilities, shape `(pairs, nodes)`, and whether every
        node converged.
    """
    problem = newsvendor_problem(_COST_PAIRS, size=size)
    result = ErgodicSolver(tol=_CONVERGENCE_TOL).solve(problem)
    stockout = lower_partial_moment(result.density, 0.0, grid=problem.grid)
    return result.density, stockout, bool(result.status.converged.all())


def newsvendor() -> dict[str, Any]:
    r"""Compare the stationary stockout probabilities with the newsvendor ratio.

    Returns:
        The grid, the data of the four nodes, per cost pair the costs, the
        ratio $h / (h + b)$, and per node the stockout probability and the
        stationary density, and per grid the largest distance of each node
        from the ratio over the cost pairs, with the observed orders.
    """
    ratio = torch.tensor(
        [newsvendor_stockout_probability(*pair) for pair in _COST_PAIRS],
        dtype=torch.float64,
    )
    density, stockout, converged = _stockouts(_NEWSVENDOR_SIZE)
    rows = []
    for size in _NEWSVENDOR_SIZES:
        _, refined, refined_converged = _stockouts(size)
        largest = (refined - ratio[:, None]).abs().amax(dim=0)
        rows.append(
            {
                "size": size,
                "spacing": newsvendor_problem(_COST_PAIRS[:1], size=size).grid.spacing,
                "converged": refined_converged,
                "errors": {
                    f"node {node}": float(f"{error:.3e}")
                    for node, error in enumerate(largest.tolist())
                },
            }
        )
    grid = newsvendor_problem(_COST_PAIRS[:1], size=_NEWSVENDOR_SIZE).grid
    return {
        "lower": grid.lower,
        "upper": grid.upper,
        "size": grid.size,
        "converged": converged,
        "nodes": [
            dict(zip(NEWSVENDOR_NODES, values, strict=True))
            for values in zip(*NEWSVENDOR_NODES.values(), strict=True)
        ],
        "pairs": [
            {
                "holding_cost": holding,
                "backlog_cost": backlog,
                "ratio": round(float(ratio[index]), _DIGITS + 2),
                "stockout": [
                    round(value, _DIGITS + 2) for value in stockout[index].tolist()
                ],
                "density": [_rounded(row) for row in density[index].tolist()],
            }
            for index, (holding, backlog) in enumerate(_COST_PAIRS)
        ],
        "refinement": {"rows": rows, "orders": observed_orders(rows)},
    }


def figure() -> dict[str, Any]:
    """Return the data of the long-horizon, convergence and newsvendor figures.

    Returns:
        The grid, the options of the solver, the stationary density and the
        ergodic constant, and per horizon the density, its distance to the
        stationary density over time, the expected cost, the average cost
        and the slope of the cost, and the errors of the ergodic solver
        under grid refinement (`convergence`), and the stockout
        probabilities against the newsvendor ratio (`newsvendor`).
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
        "convergence": convergence(),
        "newsvendor": newsvendor(),
    }
