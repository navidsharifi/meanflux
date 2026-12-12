"""Performance guard for `meanflux.solvers`.

The workload is two iterations of `FixedPointSolver` on the mean-target
game with 64 scenarios of one node, 201 grid points and 10 time steps. The
tolerance is never reached and the flags are never read, so every run does
the same work without a host read. It runs on the GPU when one is
available.
"""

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
from tests.fixture_types import GuardedBenchmark

SCENARIOS, GRID, STEPS = 64, 201, 10
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def test_fixed_point_solver(guarded_benchmark: GuardedBenchmark) -> None:
    grid = Grid(lower=-6.0, upper=8.0, size=GRID)
    points = grid.points(dtype=torch.float64)
    density = torch.exp(-points * points)
    density = density / midpoint(density, spacing=grid.spacing)
    weights = torch.linspace(-1.0, 1.0, SCENARIOS, dtype=torch.float64)[:, None]
    problem = FiniteHorizonProblem(
        hamiltonian=LinearQuadraticHamiltonian(1.0, 1.0, 2.0, dtype=torch.float64),
        grid=grid,
        time_grid=TimeGrid(horizon=1.0, steps=STEPS),
        demand=0.5,
        volatility=0.6,
        initial_density=density,
        coupling_cost=MeanTargetCouplingCost(2.0, weights, dtype=torch.float64),
    ).to(DEVICE)
    solver = FixedPointSolver(max_iter=2, tol=1e-300, check_interval=5)

    result = guarded_benchmark(lambda: solver.solve(problem), host_syncs=0)

    assert result.density.shape == (SCENARIOS, 1, STEPS + 1, GRID)
