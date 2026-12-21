"""Performance guard for `meanflux.numerics`.

The main workload is the shape of one implicit time step of a network
solve, with 64 demand scenarios, 3 nodes and 401 grid points, so 192
tridiagonal systems solved at once. A second workload with 6400 systems
exercises the hybrid path, where the batch alone occupies the device. The
upwind operators run on the same shape, once on their own and once as the
assembly and solve of a whole implicit step, and so do the quadratures of
the density and the two time steps of the MFG scheme (the HJB step with its
default Newton iterations, and the Fokker-Planck step). The factorisation
of the main workload and a solve with its factors, for the matrices and for
their transposes, are the work of a Krylov product of `NewtonSolver`. All
of them run on the GPU when one is available. The replay of
a solve captured in a CUDA graph is timed on a GPU only.
"""

import pytest
import torch

from meanflux import Grid, OrderRateHamiltonian
from meanflux.numerics import (
    fokker_planck_step,
    hjb_step,
    lower_partial_moment,
    midpoint,
    one_sided_differences,
    solve_tridiagonal,
    upwind_generator,
)
from meanflux.numerics._tridiagonal_factorization import (
    factor_tridiagonal,
    solve_factored_tridiagonal,
)
from tests.fixture_types import GuardedBenchmark
from tests.oracles import tridiagonal_system, upwind_coefficients
from tools.cuda_graphs import capture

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


def test_tridiagonal_factorization(guarded_benchmark: GuardedBenchmark) -> None:
    *matrix, _ = tridiagonal_system(SCENARIOS, NODES, size=GRID, device=DEVICE)

    factorization = guarded_benchmark(lambda: factor_tridiagonal(*matrix), host_syncs=0)

    assert factorization.thomas.shape[-2:] == (SCENARIOS, NODES)


@pytest.mark.parametrize("adjoint", [False, True], ids=["plain", "adjoint"])
def test_factored_tridiagonal_solve(
    guarded_benchmark: GuardedBenchmark, adjoint: bool
) -> None:
    *matrix, rhs = tridiagonal_system(SCENARIOS, NODES, size=GRID, device=DEVICE)
    factorization = factor_tridiagonal(*matrix)

    solution = guarded_benchmark(
        lambda: solve_factored_tridiagonal(factorization, rhs, adjoint=adjoint),
        host_syncs=0,
    )

    assert solution.shape == (SCENARIOS, NODES, GRID)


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


def time_step_workload() -> tuple[torch.Tensor, ...]:
    """Return a value function, a density, the running cost, demand, diffusion."""
    generator = torch.Generator().manual_seed(0)
    points = time_step_grid().points(dtype=torch.float64)
    value = 0.05 * points.square() + 0.1 * torch.randn(
        SCENARIOS, NODES, GRID, generator=generator, dtype=torch.float64
    )
    density = torch.rand(SCENARIOS, NODES, GRID, generator=generator).double()
    demand = 2.0 * torch.rand(SCENARIOS, NODES, generator=generator).double()
    diffusion = torch.full((NODES,), 0.5, dtype=torch.float64)
    cost = time_step_hamiltonian().running_cost(time_step_grid())
    tensors = (value, density, cost, demand, diffusion)
    return tuple(tensor.to(DEVICE) for tensor in tensors)


def time_step_grid() -> Grid:
    return Grid(lower=-20.0, upper=60.0, size=GRID)


def time_step_hamiltonian() -> OrderRateHamiltonian:
    return OrderRateHamiltonian(
        torch.tensor([1.0, 2.0, 0.5], dtype=torch.float64),
        torch.tensor([0.1, 0.3, 0.2], dtype=torch.float64),
        torch.tensor([1.0, 2.0, 4.0], dtype=torch.float64),
    )


def test_hjb_step(guarded_benchmark: GuardedBenchmark) -> None:
    value_next, _, cost, demand, diffusion = time_step_workload()
    hamiltonian = time_step_hamiltonian().to(DEVICE)
    spacing = time_step_grid().spacing

    value = guarded_benchmark(
        lambda: hjb_step(
            value_next,
            cost,
            hamiltonian=hamiltonian,
            demand=demand,
            diffusion=diffusion,
            step_size=0.01,
            spacing=spacing,
        ),
        host_syncs=0,
    )

    assert value.shape == (SCENARIOS, NODES, GRID)


def test_fokker_planck_step(guarded_benchmark: GuardedBenchmark) -> None:
    value, density, _, demand, diffusion = time_step_workload()
    hamiltonian = time_step_hamiltonian().to(DEVICE)
    spacing = time_step_grid().spacing

    density_next = guarded_benchmark(
        lambda: fokker_planck_step(
            density,
            value,
            hamiltonian=hamiltonian,
            demand=demand,
            diffusion=diffusion,
            step_size=0.01,
            spacing=spacing,
        ),
        host_syncs=0,
    )

    assert density_next.shape == (SCENARIOS, NODES, GRID)


@pytest.mark.gpu
def test_tridiagonal_graph_replay(guarded_benchmark: GuardedBenchmark) -> None:
    system = tridiagonal_system(SCENARIOS, NODES, size=GRID, device="cuda")
    graph, _ = capture(lambda: solve_tridiagonal(*system))

    guarded_benchmark(graph.replay, host_syncs=0)
