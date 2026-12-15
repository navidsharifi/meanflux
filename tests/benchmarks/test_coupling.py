"""Performance guard for `meanflux.coupling`.

The workload is the coupling cost of one time step of a network solve: 64
scenarios, 3 nodes and 401 grid points. A fixed-point iteration evaluates
it once per time step and iteration. It runs on the GPU when one is
available.
"""

import torch

from meanflux import Grid, LocalCouplingCost, MeanTargetCouplingCost
from tests.fixture_types import GuardedBenchmark

SCENARIOS, NODES, GRID = 64, 3, 401
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def test_mean_target_coupling_cost(guarded_benchmark: GuardedBenchmark) -> None:
    grid = Grid(lower=-20.0, upper=60.0, size=GRID)
    generator = torch.Generator().manual_seed(0)
    density = torch.rand(SCENARIOS, NODES, GRID, generator=generator).double()
    coupling_cost = MeanTargetCouplingCost(
        torch.tensor([1.0, 2.0, 0.5], dtype=torch.float64),
        torch.tensor([0.5, 0.0, -1.0], dtype=torch.float64),
    ).to(DEVICE)
    density = density.to(DEVICE)

    cost = guarded_benchmark(lambda: coupling_cost(density, grid=grid), host_syncs=0)

    assert cost.shape == (SCENARIOS, NODES, GRID)


def test_local_coupling_cost(guarded_benchmark: GuardedBenchmark) -> None:
    grid = Grid(lower=-20.0, upper=60.0, size=GRID)
    generator = torch.Generator().manual_seed(0)
    density = torch.rand(SCENARIOS, NODES, GRID, generator=generator).double()
    coupling_cost = LocalCouplingCost(
        torch.tensor([1.0, 2.0, 0.5], dtype=torch.float64)
    ).to(DEVICE)
    density = density.to(DEVICE)

    cost = guarded_benchmark(lambda: coupling_cost(density, grid=grid), host_syncs=0)

    assert cost.shape == (SCENARIOS, NODES, GRID)
