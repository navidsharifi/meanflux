"""Performance guard for `meanflux.solvers`.

The workload is two iterations of `FixedPointSolver` on the mean-target
game with 64 scenarios of one node, 201 grid points and 10 time steps. The
tolerance is never reached and the flags are never read, so every run does
the same work without a host read. It runs on the GPU when one is
available, where the same solve captured in a CUDA graph is timed too. The
same solve in chunks of 16 scenarios measures the cost of chunking. On the
GPU, four iterations with a host read after each are timed eagerly and with
`cuda_graph=True`, where the solver captures one iteration and replays it.
"""

from typing import Any

import pytest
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
from tools.cuda_graphs import capture

SCENARIOS, GRID, STEPS = 64, 201, 10
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def mean_target_problem(device: str) -> FiniteHorizonProblem:
    """Return the game of the workload, one scenario per mean weight."""
    grid = Grid(lower=-6.0, upper=8.0, size=GRID)
    points = grid.points(dtype=torch.float64)
    density = torch.exp(-points * points)
    density = density / midpoint(density, spacing=grid.spacing)
    weights = torch.linspace(-1.0, 1.0, SCENARIOS, dtype=torch.float64)[:, None]
    return FiniteHorizonProblem(
        hamiltonian=LinearQuadraticHamiltonian(1.0, 1.0, 2.0, dtype=torch.float64),
        grid=grid,
        time_grid=TimeGrid(horizon=1.0, steps=STEPS),
        demand=0.5,
        volatility=0.6,
        initial_density=density,
        coupling_cost=MeanTargetCouplingCost(2.0, weights, dtype=torch.float64),
    ).to(device)


SOLVER = FixedPointSolver(max_iter=2, tol=1e-300, check_interval=5)
CHUNK_SIZE = 16


def test_fixed_point_solver(guarded_benchmark: GuardedBenchmark) -> None:
    problem = mean_target_problem(DEVICE)

    result = guarded_benchmark(lambda: SOLVER.solve(problem), host_syncs=0)

    assert result.density.shape == (SCENARIOS, 1, STEPS + 1, GRID)


def test_fixed_point_solver_in_chunks(guarded_benchmark: GuardedBenchmark) -> None:
    problem = mean_target_problem(DEVICE)
    solver = FixedPointSolver(
        max_iter=2, tol=1e-300, check_interval=5, chunk_size=CHUNK_SIZE
    )

    result = guarded_benchmark(lambda: solver.solve(problem), host_syncs=0)

    assert result.density.shape == (SCENARIOS, 1, STEPS + 1, GRID)


@pytest.mark.gpu
def test_fixed_point_solver_graph_replay(guarded_benchmark: GuardedBenchmark) -> None:
    problem = mean_target_problem("cuda")
    graph, result = capture(lambda: SOLVER.solve(problem))

    guarded_benchmark(graph.replay, host_syncs=0)

    assert result.density.shape == (SCENARIOS, 1, STEPS + 1, GRID)


# Four checkpoints, one per iteration: eager, then captured and replayed three
# times with `cuda_graph=True`.
CHECKED: dict[str, Any] = {"max_iter": 4, "tol": 1e-300, "check_interval": 1}


@pytest.mark.gpu
@pytest.mark.parametrize("cuda_graph", [False, True], ids=["eager", "graph"])
def test_fixed_point_solver_with_host_reads(
    guarded_benchmark: GuardedBenchmark, cuda_graph: bool
) -> None:
    problem = mean_target_problem("cuda")
    solver = FixedPointSolver(**CHECKED, cuda_graph=cuda_graph)

    result = guarded_benchmark(lambda: solver.solve(problem), host_syncs=4)

    assert result.density.shape == (SCENARIOS, 1, STEPS + 1, GRID)
