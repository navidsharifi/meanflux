"""Performance guard for `meanflux.numerics`.

The main workload is the shape of one implicit time step of a network
solve, with 64 demand scenarios, 3 nodes and 401 grid points, so 192
tridiagonal systems solved at once. A second workload with 6400 systems
exercises the hybrid path, where the batch alone occupies the device. Both
run on the GPU when one is available.
"""

import torch

from meanflux.numerics import solve_tridiagonal
from tests.fixture_types import GuardedBenchmark
from tests.oracles import tridiagonal_system

SCENARIOS, NODES, GRID = 64, 3, 401
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def test_tridiagonal_forward(guarded_benchmark: GuardedBenchmark) -> None:
    system = tridiagonal_system(SCENARIOS, NODES, size=GRID, device=DEVICE)

    solution = guarded_benchmark(lambda: solve_tridiagonal(*system), host_syncs=0)

    assert solution.shape == (SCENARIOS, NODES, GRID)


def test_tridiagonal_forward_large_batch(guarded_benchmark: GuardedBenchmark) -> None:
    system = tridiagonal_system(100 * SCENARIOS, size=GRID, device=DEVICE)

    solution = guarded_benchmark(lambda: solve_tridiagonal(*system), host_syncs=0)

    assert solution.shape == (100 * SCENARIOS, GRID)


def test_tridiagonal_forward_and_backward(
    guarded_benchmark: GuardedBenchmark,
) -> None:
    system = [
        tensor.requires_grad_()
        for tensor in tridiagonal_system(SCENARIOS, NODES, size=GRID, device=DEVICE)
    ]

    def step() -> tuple[torch.Tensor, ...]:
        return torch.autograd.grad(solve_tridiagonal(*system).sum(), system)

    grads = guarded_benchmark(step, host_syncs=0)

    assert all(grad.shape == (SCENARIOS, NODES, GRID) for grad in grads)


def test_tridiagonal_forward_and_jvp(guarded_benchmark: GuardedBenchmark) -> None:
    system = tridiagonal_system(SCENARIOS, NODES, size=GRID, device=DEVICE)

    def step() -> tuple[torch.Tensor, torch.Tensor]:
        solution, tangent = torch.func.jvp(solve_tridiagonal, system, system)[:2]
        return solution, tangent

    solution, tangent = guarded_benchmark(step, host_syncs=0)

    assert solution.shape == (SCENARIOS, NODES, GRID)
    assert tangent.shape == (SCENARIOS, NODES, GRID)
