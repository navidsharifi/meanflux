"""Performance guard for `meanflux.solvers`.

The workload is two iterations of `FixedPointSolver` on the mean-target
game with 64 scenarios of one node, 201 grid points and 10 time steps. The
tolerance is never reached and the flags are never read, so every run does
the same work without a host read. It runs on the GPU when one is
available, where the same solve captured in a CUDA graph is timed too. The
same solve in chunks of 16 scenarios measures the cost of chunking. On the
GPU, four iterations with a host read after each are timed eagerly and with
`cuda_graph=True`, where the solver captures one iteration and replays it.

The workload of `NewtonSolver` is two iterations on the same game, each
with the default of ten GMRES iterations, without a host read, and the same
solve in chunks of 16 scenarios. On the GPU, four iterations with a host
read after each are timed eagerly and with `cuda_graph=True`.

The workload of `GaussSeidelSolver` is two sweeps over a distribution
network of 7 nodes in three levels, with 16 scenarios on 201 grid points and
10 time steps, each level solved by two iterations of `FixedPointSolver`,
again without a host read.

The workload of `ErgodicSolver` is two iterations of each of its three
stages on the congestion game with 16 scenarios on 201 grid points, again
without a host read. On the GPU, four iterations of each stage with a host
read after each are timed eagerly and with `cuda_graph=True`.

The workload of `GaussSeidelSolver` on an ergodic network is two sweeps over
the same distribution network of 7 nodes, with 16 scenarios on 201 grid
points, each level solved by two iterations of each stage of
`ErgodicSolver`, without a host read.

The workload of `ContinuationSolver` is the congestion game with 4
congestion costs as the points of one sequence, each point solved from the
density of the point before by two iterations of each stage of
`ErgodicSolver`, without a host read. The points are solved one after
another, so the time grows with their number on every device.
"""

from typing import Any

import pytest
import torch

from meanflux import (
    ContinuationSolver,
    ErgodicProblem,
    ErgodicSolver,
    FiniteHorizonProblem,
    FixedPointSolver,
    GaussSeidelSolver,
    Grid,
    LinearQuadraticHamiltonian,
    LocalCouplingCost,
    MeanTargetCouplingCost,
    NewtonSolver,
    OrderRateHamiltonian,
    SupplyNetwork,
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


def test_newton_solver(guarded_benchmark: GuardedBenchmark) -> None:
    problem = mean_target_problem(DEVICE)
    solver = NewtonSolver(max_iter=2, tol=1e-300, check_interval=5)

    result = guarded_benchmark(lambda: solver.solve(problem), host_syncs=0)

    assert result.density.shape == (SCENARIOS, 1, STEPS + 1, GRID)


def test_newton_solver_in_chunks(guarded_benchmark: GuardedBenchmark) -> None:
    problem = mean_target_problem(DEVICE)
    solver = NewtonSolver(
        max_iter=2, tol=1e-300, check_interval=5, chunk_size=CHUNK_SIZE
    )

    result = guarded_benchmark(lambda: solver.solve(problem), host_syncs=0)

    assert result.density.shape == (SCENARIOS, 1, STEPS + 1, GRID)


@pytest.mark.gpu
@pytest.mark.parametrize("cuda_graph", [False, True], ids=["eager", "graph"])
def test_newton_solver_with_host_reads(
    guarded_benchmark: GuardedBenchmark, cuda_graph: bool
) -> None:
    problem = mean_target_problem("cuda")
    solver = NewtonSolver(**CHECKED, cuda_graph=cuda_graph)

    result = guarded_benchmark(lambda: solver.solve(problem), host_syncs=4)

    assert result.density.shape == (SCENARIOS, 1, STEPS + 1, GRID)


NETWORK_SCENARIOS = 16


def network_problem(device: str) -> FiniteHorizonProblem:
    """Return the network game of the workload, one scenario per backlog cost."""
    grid = Grid(lower=-6.0, upper=8.0, size=GRID)
    points = grid.points(dtype=torch.float64)
    density = torch.exp(-0.5 * (points - 2.0) ** 2)
    density = density / midpoint(density, spacing=grid.spacing)
    network = SupplyNetwork.distribution([2, 2])
    backlog = torch.linspace(1.0, 4.0, NETWORK_SCENARIOS, dtype=torch.float64)
    backlog = backlog[:, None].expand(-1, network.num_nodes)
    leaves = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float64)
    return FiniteHorizonProblem(
        hamiltonian=OrderRateHamiltonian(1.0, 0.1, backlog, dtype=torch.float64),
        grid=grid,
        time_grid=TimeGrid(horizon=1.0, steps=STEPS),
        demand=leaves[:, None],
        volatility=0.6,
        initial_density=density,
        coupling_cost=LocalCouplingCost(0.5, dtype=torch.float64),
        network=network,
    ).to(device)


def test_gauss_seidel_solver(guarded_benchmark: GuardedBenchmark) -> None:
    problem = network_problem(DEVICE)
    solver = GaussSeidelSolver(SOLVER, max_iter=2, tol=1e-300, check_interval=5)

    result = guarded_benchmark(lambda: solver.solve(problem), host_syncs=0)

    assert result.density.shape == (NETWORK_SCENARIOS, 7, STEPS + 1, GRID)


def test_gauss_seidel_aitken(guarded_benchmark: GuardedBenchmark) -> None:
    problem = network_problem(DEVICE)
    solver = GaussSeidelSolver(
        SOLVER, acceleration="aitken", max_iter=2, tol=1e-300, check_interval=5
    )
    result = guarded_benchmark(lambda: solver.solve(problem), host_syncs=0)
    assert result.density.shape == (NETWORK_SCENARIOS, 7, STEPS + 1, GRID)


ERGODIC_SCENARIOS = 16


def congestion_problem(
    device: str, scenarios: int = ERGODIC_SCENARIOS
) -> ErgodicProblem:
    """Return the ergodic game of the workload, one scenario per congestion cost."""
    costs = torch.linspace(0.5, 4.0, scenarios, dtype=torch.float64)[:, None]
    return ErgodicProblem(
        hamiltonian=OrderRateHamiltonian(1.0, 0.5, 4.0, dtype=torch.float64),
        grid=Grid(lower=-6.0, upper=8.0, size=GRID),
        demand=0.8,
        volatility=0.5,
        coupling_cost=LocalCouplingCost(costs),
    ).to(device)


def test_ergodic_solver(guarded_benchmark: GuardedBenchmark) -> None:
    problem = congestion_problem(DEVICE)
    solver = ErgodicSolver(max_iter=2, tol=1e-300, check_interval=5)

    result = guarded_benchmark(lambda: solver.solve(problem), host_syncs=0)

    assert result.density.shape == (ERGODIC_SCENARIOS, 1, GRID)


def test_ergodic_solver_from_running_cost(guarded_benchmark: GuardedBenchmark) -> None:
    problem = congestion_problem(DEVICE)
    solver = ErgodicSolver(
        hjb_start="running_cost", max_iter=2, tol=1e-300, check_interval=5
    )
    result = guarded_benchmark(lambda: solver.solve(problem), host_syncs=0)

    assert result.density.shape == (ERGODIC_SCENARIOS, 1, GRID)


@pytest.mark.gpu
@pytest.mark.parametrize("cuda_graph", [False, True], ids=["eager", "graph"])
def test_ergodic_solver_with_host_reads(
    guarded_benchmark: GuardedBenchmark, cuda_graph: bool
) -> None:
    problem = congestion_problem("cuda")
    solver = ErgodicSolver(**CHECKED, cuda_graph=cuda_graph)

    # Four checkpoints in each of the three stages.
    result = guarded_benchmark(lambda: solver.solve(problem), host_syncs=12)

    assert result.density.shape == (ERGODIC_SCENARIOS, 1, GRID)


def ergodic_network_problem(device: str) -> ErgodicProblem:
    """Return the ergodic network of the workload, one scenario per backlog cost."""
    network = SupplyNetwork.distribution([2, 2])
    backlog = torch.linspace(2.0, 6.0, NETWORK_SCENARIOS, dtype=torch.float64)
    backlog = backlog[:, None].expand(-1, network.num_nodes)
    leaves = torch.tensor([0.0, 0.0, 0.0, 0.3, 0.3, 0.3, 0.3], dtype=torch.float64)
    return ErgodicProblem(
        hamiltonian=OrderRateHamiltonian(1.0, 0.1, backlog, dtype=torch.float64),
        grid=Grid(lower=-6.0, upper=8.0, size=GRID),
        demand=leaves,
        volatility=0.6,
        coupling_cost=LocalCouplingCost(0.5, dtype=torch.float64),
        network=network,
    ).to(device)


def test_gauss_seidel_solver_on_an_ergodic_network(
    guarded_benchmark: GuardedBenchmark,
) -> None:
    problem = ergodic_network_problem(DEVICE)
    node_solver = ErgodicSolver(max_iter=2, tol=1e-300, check_interval=5)
    solver = GaussSeidelSolver(node_solver, max_iter=2, tol=1e-300, check_interval=5)

    result = guarded_benchmark(lambda: solver.solve(problem), host_syncs=0)

    assert result.density.shape == (NETWORK_SCENARIOS, 7, GRID)


CONTINUATION_POINTS = 4


def test_continuation_solver(guarded_benchmark: GuardedBenchmark) -> None:
    problem = congestion_problem(DEVICE, CONTINUATION_POINTS)
    solver = ContinuationSolver(ErgodicSolver(max_iter=2, tol=1e-300, check_interval=5))

    result = guarded_benchmark(lambda: solver.solve(problem), host_syncs=0)

    assert result.density.shape == (CONTINUATION_POINTS, 1, GRID)
