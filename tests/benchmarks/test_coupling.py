"""Performance guard for `meanflux.coupling`.

The workload is the coupling of one time step of a network solve: 64
scenarios, 3 nodes and 401 grid points. A fixed-point iteration evaluates
it once per time step and iteration, and so do the order flow and the
fill factor between the nodes. It runs on the GPU when one is available.
"""

import torch

from meanflux import Grid, LocalCouplingCost, MeanTargetCouplingCost, SupplyNetwork
from meanflux.coupling import fill_factor, order_flow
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


def test_order_flow(guarded_benchmark: GuardedBenchmark) -> None:
    grid = Grid(lower=-20.0, upper=60.0, size=GRID)
    generator = torch.Generator().manual_seed(0)
    order_rate = torch.rand(SCENARIOS, NODES, GRID, generator=generator).double()
    density = torch.rand(SCENARIOS, NODES, GRID, generator=generator).double()
    weight = torch.tensor([1.0, 2.0, 0.5], dtype=torch.float64)
    network = SupplyNetwork.serial(NODES).to(DEVICE)
    order_rate, density, weight = (
        tensor.to(DEVICE) for tensor in (order_rate, density, weight)
    )

    flow = guarded_benchmark(
        lambda: order_flow(
            order_rate, density, network=network, grid=grid, population_weight=weight
        ),
        host_syncs=0,
    )

    assert flow.shape == (SCENARIOS, NODES)


def test_fill_factor(guarded_benchmark: GuardedBenchmark) -> None:
    grid = Grid(lower=-20.0, upper=60.0, size=GRID)
    generator = torch.Generator().manual_seed(0)
    density = torch.rand(SCENARIOS, NODES, GRID, generator=generator).double()
    network = SupplyNetwork.serial(NODES).to(DEVICE)
    density = density.to(DEVICE)

    rationed = guarded_benchmark(
        lambda: fill_factor(density, network=network, grid=grid), host_syncs=0
    )

    assert rationed.shape == (SCENARIOS, NODES)
