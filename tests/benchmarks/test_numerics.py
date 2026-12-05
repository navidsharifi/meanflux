"""Performance guard for `meanflux.numerics`.

The main workload is the shape of one implicit time step of a network
solve, with 64 demand scenarios, 3 nodes and 401 grid points, so 192
tridiagonal systems solved at once. A second workload with 6400 systems
exercises the hybrid path, where the batch alone occupies the device. The
upwind operators run on the same shape, once on their own and once as the
assembly and solve of a whole implicit step, and so do the quadratures of
the density. All of them run on the GPU when one is available. The replay of
a solve captured in a CUDA graph is timed on a GPU only.
"""

import pytest
import torch

from meanflux import Grid
from meanflux.numerics import (
    lower_partial_moment,
    midpoint,
    one_sided_differences,
    solve_tridiagonal,
    upwind_generator,
)
from tests.fixture_types import GuardedBenchmark
from tests.oracles import tridiagonal_system, upwind_coefficients
from tools.tridiagonal_levels import captured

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


def test_one_sided_differences(guarded_benchmark: GuardedBenchmark) -> None:
    values = torch.randn(SCENARIOS, NODES, GRID, dtype=torch.float64, device=DEVICE)

    forward, backward = guarded_benchmark(
        lambda: one_sided_differences(values, spacing=0.2), host_syncs=0
    )

    assert forward.shape == backward.shape == (SCENARIOS, NODES, GRID)


def test_upwind_generator(guarded_benchmark: GuardedBenchmark) -> None:
    coefficients = upwind_coefficients(SCENARIOS, NODES, size=GRID, device=DEVICE)

    lower, diagonal, upper = guarded_benchmark(
        lambda: upwind_generator(*coefficients, spacing=0.2), host_syncs=0
    )

    assert lower.shape == diagonal.shape == upper.shape == (SCENARIOS, NODES, GRID)


def test_implicit_upwind_step(guarded_benchmark: GuardedBenchmark) -> None:
    coefficients = upwind_coefficients(SCENARIOS, NODES, size=GRID, device=DEVICE)
    values = torch.randn(SCENARIOS, NODES, GRID, dtype=torch.float64, device=DEVICE)
    step = 0.01

    def implicit_step() -> torch.Tensor:
        lower, diagonal, upper = upwind_generator(*coefficients, spacing=0.2)
        return solve_tridiagonal(
            -step * lower, 1.0 - step * diagonal, -step * upper, values
        )

    solution = guarded_benchmark(implicit_step, host_syncs=0)

    assert solution.shape == (SCENARIOS, NODES, GRID)


def test_midpoint(guarded_benchmark: GuardedBenchmark) -> None:
    density = torch.rand(SCENARIOS, NODES, GRID, dtype=torch.float64, device=DEVICE)

    mass = guarded_benchmark(lambda: midpoint(density, spacing=0.2), host_syncs=0)

    assert mass.shape == (SCENARIOS, NODES)


def test_lower_partial_moment(guarded_benchmark: GuardedBenchmark) -> None:
    grid = Grid(lower=-20.0, upper=60.0, size=GRID)
    density = torch.rand(SCENARIOS, NODES, GRID, dtype=torch.float64, device=DEVICE)

    backlog = guarded_benchmark(
        lambda: lower_partial_moment(density, 0.0, grid=grid, order=1), host_syncs=0
    )

    assert backlog.shape == (SCENARIOS, NODES)


@pytest.mark.gpu
def test_tridiagonal_graph_replay(guarded_benchmark: GuardedBenchmark) -> None:
    system = tridiagonal_system(SCENARIOS, NODES, size=GRID, device="cuda")
    replay = captured(lambda: solve_tridiagonal(*system))

    guarded_benchmark(replay, host_syncs=0)
