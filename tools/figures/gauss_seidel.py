r"""Data of the figure of the Gauss-Seidel sweeps.

The figure follows `meanflux.GaussSeidelSolver` around
`meanflux.ErgodicSolver` on a stationary network of six nodes, a factory
that supplies two wholesalers, which supply three retailers. Only the
retailers face a demand of their own. The game is solved twice, with
rationing and without it.

Sweep $s$ of a run is the solve with at most $s$ sweeps, so the figure
shows the iterates of the solver itself. It records for every sweep the
residual, which is the largest change of the fill factor, and for every
node the demand it faces (`meanflux.coupling.order_flow` added to its own
demand), the fill factor of its orders (`meanflux.coupling.fill_factor`
with rationing, and the factor given to the problem without it), its
stockout probability and its mean inventory.

Without a coupling cost the stationary stockout probability of a node is
the newsvendor ratio $h / (h + b)$ at every demand, which the figure
records as the reference of the stockouts.
"""

from typing import Any

import torch

from meanflux import (
    ErgodicProblem,
    ErgodicResult,
    ErgodicSolver,
    GaussSeidelSolver,
    Grid,
    OrderRateHamiltonian,
    SupplyNetwork,
)
from meanflux.coupling import fill_factor, order_flow
from meanflux.numerics import lower_partial_moment, midpoint
from tools.figures.network import structure

__all__ = ["figure"]

_SUPPLIER = (None, 0, 0, 1, 1, 2)
"""Supplier of every node: a factory, two wholesalers and three retailers."""

_ROLES = ("factory", "wholesaler", "retailer")
"""Name of the nodes of every level, from the root to the leaves."""

_ORDERING_COST = 1.0
_HOLDING_COST = (0.3, 0.25, 0.25, 0.2, 0.2, 0.2)
_BACKLOG_COST = (0.6, 0.8, 0.8, 1.5, 1.5, 1.5)
_DEMAND = (0.0, 0.0, 0.0, 0.5, 0.3, 0.6)
_VOLATILITY = (0.9, 0.8, 0.8, 0.6, 0.6, 0.6)
_FILL_FACTOR = 1.0
"""Fill factor given to the problem, which the first sweep starts from."""

_GRID = (-8.0, 10.0, 161)
_TOL = 1e-11
_MAX_SWEEPS = 8
_DIGITS = 5


def _rounded(values: torch.Tensor) -> list[float]:
    return [round(value, _DIGITS) for value in values.tolist()]


def _problem(*, rationing: bool) -> ErgodicProblem:
    """Return the stationary network of the figure in double precision."""
    lower, upper, size = _GRID
    dtype = torch.float64
    return ErgodicProblem(
        hamiltonian=OrderRateHamiltonian(
            _ORDERING_COST,
            torch.tensor(_HOLDING_COST, dtype=dtype),
            torch.tensor(_BACKLOG_COST, dtype=dtype),
            dtype=dtype,
        ),
        grid=Grid(lower=lower, upper=upper, size=size),
        demand=torch.tensor(_DEMAND, dtype=dtype),
        volatility=torch.tensor(_VOLATILITY, dtype=dtype),
        fill_factor=_FILL_FACTOR,
        network=SupplyNetwork(_SUPPLIER),
        population_weight=1.0,
        rationing=rationing,
    )


def _sweep(problem: ErgodicProblem, result: ErgodicResult) -> dict[str, Any]:
    """Return the residual and the state of every node after a sweep."""
    network = problem.network
    assert network is not None
    grid = problem.grid
    points = grid.points(dtype=result.density.dtype)
    orders = order_flow(result.order_rate, result.density, network=network, grid=grid)
    filled = (
        fill_factor(result.density, network=network, grid=grid)
        if problem.rationing
        else problem.fill_factor.expand_as(problem.demand)
    )
    stockout = lower_partial_moment(result.density, 0.0, grid=grid, order=0)
    mean = midpoint(points * result.density, spacing=grid.spacing)
    return {
        "residual": float(result.status.residual),
        "demand": _rounded(problem.demand + orders),
        "fill_factor": _rounded(filled),
        "stockout": _rounded(stockout.squeeze(-1)),
        "mean": _rounded(mean.squeeze(-1)),
    }


def _run(name: str, *, rationing: bool) -> dict[str, Any]:
    """Return every sweep of the solve of the network of the figure."""
    problem = _problem(rationing=rationing)
    node_solver = ErgodicSolver(tol=_TOL)
    sweeps = []
    converged = False
    for count in range(1, _MAX_SWEEPS + 1):
        solver: GaussSeidelSolver[ErgodicProblem, ErgodicResult] = GaussSeidelSolver(
            node_solver, max_iter=count, tol=_TOL
        )
        result = solver.solve(problem)
        sweeps.append(_sweep(problem, result))
        converged = bool(result.status.converged)
        if converged:
            break
    return {
        "name": name,
        "rationing": rationing,
        "converged": converged,
        "boundary_density": float(result.relative_boundary_density().max()),
        "sweeps": sweeps,
    }


def figure() -> dict[str, Any]:
    """Return the data of the figure of the Gauss-Seidel sweeps.

    Returns:
        The grid, the tolerance, the structure of the network, the name,
        the costs, the demand, the volatility, the given fill factor and
        the newsvendor ratio of every node, and per run its name, whether
        it rations, whether it converged, the largest relative density at
        the ends of the grid, and the record of every sweep.
    """
    lower, upper, size = _GRID
    network = structure(SupplyNetwork(_SUPPLIER))
    nodes = [
        {
            "role": _ROLES[level],
            "holding_cost": holding,
            "backlog_cost": backlog,
            "demand": demand,
            "volatility": volatility,
            "fill_factor": _FILL_FACTOR,
            "ratio": round(holding / (holding + backlog), _DIGITS),
        }
        for level, holding, backlog, demand, volatility in zip(
            network["level"],
            _HOLDING_COST,
            _BACKLOG_COST,
            _DEMAND,
            _VOLATILITY,
            strict=True,
        )
    ]
    return {
        "lower": lower,
        "upper": upper,
        "size": size,
        "tol": _TOL,
        "ordering_cost": _ORDERING_COST,
        "network": network,
        "nodes": nodes,
        "runs": [
            _run("with rationing", rationing=True),
            _run("without rationing", rationing=False),
        ],
    }
