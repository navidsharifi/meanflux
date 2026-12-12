"""Performance guard for `meanflux.hamiltonians`.

The workload is the HJB part of one implicit time step of a network solve:
64 scenarios, 3 nodes and 401 grid points. The numerical Hamiltonian gives
the residual and the drifts give the linearised operator, so a Newton step
calls both, or the joint method that returns them from one preparation.
It runs on the GPU when one is available.
"""

import torch

from meanflux import OrderRateHamiltonian
from tests.fixture_types import GuardedBenchmark

SCENARIOS, NODES, GRID = 64, 3, 401
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def workload() -> tuple[OrderRateHamiltonian, tuple[torch.Tensor, ...]]:
    generator = torch.Generator().manual_seed(0)
    hamiltonian = OrderRateHamiltonian(
        torch.tensor([1.0, 2.0, 0.5], dtype=torch.float64),
        torch.tensor([0.1, 0.3, 0.2], dtype=torch.float64),
        torch.tensor([1.0, 2.0, 4.0], dtype=torch.float64),
    ).to(DEVICE)
    shape = (SCENARIOS, NODES, GRID)
    forward = 4.0 * torch.rand(shape, generator=generator, dtype=torch.float64) - 3.0
    backward = 4.0 * torch.rand(shape, generator=generator, dtype=torch.float64) - 3.0
    demand = 2.0 * torch.rand(SCENARIOS, NODES, generator=generator).double()
    fill = torch.rand(SCENARIOS, NODES, generator=generator, dtype=torch.float64)
    inputs = tuple(tensor.to(DEVICE) for tensor in (forward, backward, demand, fill))
    return hamiltonian, inputs


def test_numerical_hamiltonian(guarded_benchmark: GuardedBenchmark) -> None:
    hamiltonian, inputs = workload()

    value = guarded_benchmark(
        lambda: hamiltonian.numerical_hamiltonian(*inputs), host_syncs=0
    )

    assert value.shape == (SCENARIOS, NODES, GRID)


def test_upwind_drifts(guarded_benchmark: GuardedBenchmark) -> None:
    hamiltonian, inputs = workload()

    upward, downward = guarded_benchmark(
        lambda: hamiltonian.upwind_drifts(*inputs), host_syncs=0
    )

    assert upward.shape == downward.shape == (SCENARIOS, NODES, GRID)


def test_numerical_hamiltonian_and_drifts(guarded_benchmark: GuardedBenchmark) -> None:
    hamiltonian, inputs = workload()

    value, upward, downward = guarded_benchmark(
        lambda: hamiltonian.numerical_hamiltonian_and_drifts(*inputs), host_syncs=0
    )

    assert value.shape == upward.shape == downward.shape == (SCENARIOS, NODES, GRID)
