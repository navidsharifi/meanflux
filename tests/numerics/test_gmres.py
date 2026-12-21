"""Tests for `meanflux.numerics._gmres`.

The reference is a dense solve of the same system. A system is given to
`gmres` through its matrix product, so the tests build small dense matrices
and wrap them.
"""

from collections.abc import Callable

import pytest
import torch
from torch.autograd import gradcheck, gradgradcheck

from meanflux.numerics._gmres import gmres
from tests.fixture_types import HostSyncCounter, OperationCounter
from tests.tolerances import rounding_tolerance

SIZE = 8

# Tensor operations of one iteration on top of the product with the matrix
# (see `test_operation_count_per_iteration_is_fixed`).
OPERATIONS_PER_ITERATION = 31


def product(matrix: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return the product with `matrix`, shape `(*batch, n, n)`, as an operator."""
    return lambda vector: (matrix @ vector.unsqueeze(-1)).squeeze(-1)


def system(
    *batch: int,
    seed: int = 0,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return matrices near the identity and right-hand sides, in `dtype`."""
    generator = torch.Generator().manual_seed(seed)
    perturbation = torch.randn(*batch, SIZE, SIZE, generator=generator)
    matrix = torch.eye(SIZE) + 0.3 * perturbation
    rhs = torch.randn(*batch, SIZE, generator=generator)
    return matrix.to(dtype=dtype, device=device), rhs.to(dtype=dtype, device=device)


def dense_solution(matrix: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Return the solution of the dense system."""
    solution: torch.Tensor = torch.linalg.solve(matrix, rhs.unsqueeze(-1)).squeeze(-1)
    return solution


def residual_norm(
    matrix: torch.Tensor, rhs: torch.Tensor, solution: torch.Tensor
) -> torch.Tensor:
    """Return the norm of the residual of every system."""
    norm: torch.Tensor = torch.linalg.vector_norm(
        rhs - product(matrix)(solution), dim=-1
    )
    return norm


# Agreement with dense references.


def test_iterate_of_a_full_krylov_space_is_the_dense_solution() -> None:
    matrix, rhs = system(5)

    solution = gmres(product(matrix), rhs, iterations=SIZE)

    torch.testing.assert_close(
        solution, dense_solution(matrix, rhs), rtol=1e-10, atol=1e-10
    )


@pytest.mark.parametrize("iterations", [1, 3, 6])
def test_iterate_minimises_the_residual_over_the_krylov_space(iterations: int) -> None:
    matrix, rhs = system()
    powers = [rhs]
    for _ in range(iterations - 1):
        powers.append(matrix @ powers[-1])
    krylov = torch.stack(powers, dim=-1)
    weights = torch.linalg.lstsq(matrix @ krylov, rhs.unsqueeze(-1)).solution
    expected = (krylov @ weights).squeeze(-1)

    solution = gmres(product(matrix), rhs, iterations=iterations)

    # The monomial basis of the reference is ill conditioned, so the residuals
    # are compared closely and the iterates less so.
    torch.testing.assert_close(
        residual_norm(matrix, rhs, solution),
        residual_norm(matrix, rhs, expected),
        rtol=1e-9,
        atol=0.0,
    )
    torch.testing.assert_close(solution, expected, rtol=1e-6, atol=1e-6)


def test_residual_does_not_grow_with_the_iterations() -> None:
    matrix, rhs = system(4)

    norms = torch.stack(
        [
            residual_norm(
                matrix, rhs, gmres(product(matrix), rhs, iterations=iterations)
            )
            for iterations in range(1, SIZE + 1)
        ]
    )

    assert bool((norms[0] < rhs.norm(dim=-1)).all())
    assert bool((norms.diff(dim=0) <= rounding_tolerance(torch.float64)).all())
    assert bool((norms[-1] < 1e-10).all())


# Krylov spaces that stop growing.


@pytest.mark.parametrize("iterations", [1, 2, 5])
def test_identity_is_solved_by_the_first_iteration(iterations: int) -> None:
    _, rhs = system(3)

    solution = gmres(lambda vector: vector, rhs, iterations=iterations)

    torch.testing.assert_close(
        solution, rhs, rtol=rounding_tolerance(torch.float64), atol=0.0
    )


@pytest.mark.parametrize("iterations", [3, 4, SIZE, SIZE + 4])
def test_low_rank_change_of_the_identity_is_solved_in_rank_plus_one_iterations(
    iterations: int,
) -> None:
    # The Krylov space of the identity plus a matrix of rank two has three
    # dimensions. Later iterations find no new direction, also beyond the
    # size of the system.
    generator = torch.Generator().manual_seed(1)
    left = torch.randn(SIZE, 2, generator=generator, dtype=torch.float64)
    right = torch.randn(SIZE, 2, generator=generator, dtype=torch.float64)
    matrix = torch.eye(SIZE, dtype=torch.float64) + 0.3 * left @ right.T
    rhs = torch.randn(SIZE, generator=generator, dtype=torch.float64)

    solution = gmres(product(matrix), rhs, iterations=iterations)

    torch.testing.assert_close(
        solution, dense_solution(matrix, rhs), rtol=1e-11, atol=1e-11
    )


def test_right_hand_side_of_zero_gives_zero() -> None:
    matrix, _ = system()

    solution = gmres(
        product(matrix), torch.zeros(SIZE, dtype=torch.float64), iterations=4
    )

    assert torch.equal(solution, torch.zeros(SIZE, dtype=torch.float64))


def test_systems_of_a_batch_stop_growing_at_their_own_iteration() -> None:
    # One system with a zero right-hand side, one with the identity, one
    # of rank one above it and a full one, solved together.
    matrix, rhs = system(4)
    identity = torch.eye(SIZE, dtype=torch.float64)
    matrix = matrix.clone()
    matrix[1] = identity
    matrix[2] = identity + 0.5 * torch.outer(rhs[0], rhs[3])
    rhs = rhs.clone()
    rhs[0] = 0.0

    solution = gmres(product(matrix), rhs, iterations=SIZE)

    assert bool(solution.isfinite().all())
    torch.testing.assert_close(
        solution, dense_solution(matrix, rhs), rtol=1e-10, atol=1e-10
    )


# Batches, devices and dtypes.


@pytest.mark.parametrize("iterations", [2, SIZE])
def test_batched_solve_equals_looped_solves(iterations: int) -> None:
    matrix, rhs = system(2, 3)

    batched = gmres(product(matrix), rhs, iterations=iterations)

    assert batched.shape == (2, 3, SIZE)
    for first in range(2):
        for second in range(3):
            alone = gmres(
                product(matrix[first, second]),
                rhs[first, second],
                iterations=iterations,
            )
            # Rounding is relative to the solution, whose entries reach 17.
            scale = float(alone.abs().max())
            torch.testing.assert_close(
                batched[first, second],
                alone,
                rtol=0.0,
                atol=rounding_tolerance(torch.float64) * scale,
            )


def test_vmap_over_the_systems_equals_the_batched_solve() -> None:
    matrix, rhs = system(4)

    def solve(one_matrix: torch.Tensor, one_rhs: torch.Tensor) -> torch.Tensor:
        return gmres(product(one_matrix), one_rhs, iterations=5)

    mapped = torch.func.vmap(solve)(matrix, rhs)

    torch.testing.assert_close(
        mapped,
        gmres(product(matrix), rhs, iterations=5),
        rtol=0.0,
        atol=rounding_tolerance(torch.float64),
    )


def test_solve_preserves_device_and_dtype(
    device: torch.device, dtype: torch.dtype
) -> None:
    matrix, rhs = system(3, dtype=dtype, device=device)

    solution = gmres(product(matrix), rhs, iterations=SIZE)

    assert solution.shape == rhs.shape
    assert solution.device.type == device.type
    assert solution.dtype == dtype
    relative = residual_norm(matrix, rhs, solution) / rhs.norm(dim=-1)
    assert float(relative.max()) < rounding_tolerance(dtype, multiple=1e4)


# Gradients.


@pytest.mark.parametrize("iterations", [3, SIZE])
def test_gradients_are_correct(iterations: int) -> None:
    matrix, rhs = system(2)
    inputs = (matrix.requires_grad_(), rhs.requires_grad_())

    def solve(one_matrix: torch.Tensor, one_rhs: torch.Tensor) -> torch.Tensor:
        return gmres(product(one_matrix), one_rhs, iterations=iterations)

    assert gradcheck(solve, inputs)
    assert gradgradcheck(solve, inputs)


def test_gradient_in_the_right_hand_side_is_finite_once_the_space_stops_growing() -> (
    None
):
    # With the identity the space stops at the first vector, and the masks
    # keep the square roots of the later, zero norms out of the gradient.
    _, rhs = system(2)
    rhs.requires_grad_()

    def solve(one_rhs: torch.Tensor) -> torch.Tensor:
        return gmres(lambda vector: vector, one_rhs, iterations=4)

    assert gradcheck(solve, (rhs,))
    assert gradgradcheck(solve, (rhs,))


# Budgets.


def test_solve_never_synchronises(host_sync_counter: HostSyncCounter) -> None:
    matrix, rhs = system(3)

    with host_sync_counter() as syncs:
        gmres(product(matrix), rhs, iterations=4)

    assert syncs == []


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype")
def test_solve_has_no_synchronising_operator_on_a_gpu() -> None:
    matrix, rhs = system(3, device="cuda")
    gmres(product(matrix), rhs, iterations=4)
    torch.cuda.synchronize()

    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        gmres(product(matrix), rhs, iterations=4)
    finally:
        torch.cuda.set_sync_debug_mode(previous)


def test_operation_count_per_iteration_is_fixed(
    operation_counter: OperationCounter,
) -> None:
    _, rhs = system(3)
    counts = []
    for iterations in (1, 2, 3):
        with operation_counter() as operations:
            gmres(lambda vector: vector, rhs, iterations=iterations)
        counts.append(len(operations))

    assert counts[1] - counts[0] == OPERATIONS_PER_ITERATION
    assert counts[2] - counts[1] == OPERATIONS_PER_ITERATION


# Validation.


@pytest.mark.parametrize(
    ("iterations", "error"), [(0, ValueError), (-1, ValueError), (2.0, TypeError)]
)
def test_iterations_are_validated(iterations: int, error: type[Exception]) -> None:
    _, rhs = system()

    with pytest.raises(error, match="iterations"):
        gmres(lambda vector: vector, rhs, iterations=iterations)
