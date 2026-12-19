"""Performance guard for the tensor routines of `meanflux.core`.

The workload is one coupling step of a network solve: a per-node quantity
of 64 scenarios is summed over the customers of every node of a
distribution network with 3 levels and 111 nodes. It runs on the GPU when
one is available.
"""

import torch

from meanflux import SupplyNetwork
from tests.fixture_types import GuardedBenchmark

SCENARIOS = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def test_network_sum_customers(guarded_benchmark: GuardedBenchmark) -> None:
    network = SupplyNetwork.distribution([10, 10], device=DEVICE)
    values = torch.rand(SCENARIOS, network.num_nodes, dtype=torch.float64).to(DEVICE)

    total = guarded_benchmark(lambda: network.sum_customers(values), host_syncs=0)

    assert total.shape == (SCENARIOS, network.num_nodes)


def test_network_gather_supplier(guarded_benchmark: GuardedBenchmark) -> None:
    network = SupplyNetwork.distribution([10, 10], device=DEVICE)
    values = torch.rand(SCENARIOS, network.num_nodes, dtype=torch.float64).to(DEVICE)

    read = guarded_benchmark(lambda: network.gather_supplier(values), host_syncs=0)

    assert read.shape == (SCENARIOS, network.num_nodes)
