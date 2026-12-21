"""Tests for `meanflux.numerics._tridiagonal_factorization`.

The references are a dense solve of the same system and
`meanflux.numerics.solve_tridiagonal`, which eliminates the matrix and the
right-hand side together. A factorisation must give the same solution, the
same derivatives and the same behaviour under `torch.func` for the matrix
and for its transpose.
"""

from collections.abc import Callable

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from torch.autograd import gradcheck, gradgradcheck

from meanflux.numerics import solve_tridiagonal, upwind_generator
from meanflux.numerics._tridiagonal_factorization import (
    TridiagonalFactorization,
    _factors,
    factor_tridiagonal,
    solve_factored_tridiagonal,
)
from tests.fixture_types import HostSyncCounter, OperationCounter
from tests.oracles import (
    dense_tridiagonal,
    solve_dense,
    tridiagonal_system,
    upwind_coefficients,
)
from tests.tolerances import rounding_tolerance
from tools.operations import MemoryRecorder

SIZES = (1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 64, 401)

System = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def factored(system: System, *, levels: int) -> TridiagonalFactorization:
    """Return the factorisation of a system with a given number of levels."""
    matrix = system[:3]
    return TridiagonalFactorization(*matrix, *_factors(*matrix, levels=levels))


def solve(
    lower: torch.Tensor,
    diagonal: torch.Tensor,
    upper: torch.Tensor,
    rhs: torch.Tensor,
    *,
    adjoint: bool = False,
) -> torch.Tensor:
    """Factor the matrix and solve, with the signature of `solve_tridiagonal`."""
    factorization = factor_tridiagonal(lower, diagonal, upper)
    return solve_factored_tridiagonal(factorization, rhs, adjoint=adjoint)


def solve_dense_transposed(*system: torch.Tensor) -> torch.Tensor:
    """Solve with the transpose of the dense matrix, by `torch.linalg.solve`."""
    *matrix, rhs = system
    dense = dense_tridiagonal(*matrix).mT
    solution: torch.Tensor = torch.linalg.solve(dense, rhs.unsqueeze(-1))
    return solution.squeeze(-1)


def rows_of(size: int, levels: int) -> int:
    """Return the rows of the Thomas phase, none after full reduction."""
    return 0 if levels == (size - 1).bit_length() else -(-size // (1 << levels))


# Agreement with dense references and with the solver.


@pytest.mark.parametrize("size", SIZES)
def test_solve_matches_the_dense_solve(
    size: int, device: torch.device, dtype: torch.dtype
) -> None:
    system = tridiagonal_system(3, size=size, device=device, dtype=dtype)

    solution = solve(*system)

    tolerance = rounding_tolerance(dtype)
    torch.testing.assert_close(
        solution, solve_dense(*system), rtol=tolerance, atol=tolerance
    )


@pytest.mark.parametrize("size", SIZES)
def test_adjoint_solve_matches_the_dense_transposed_solve(
    size: int, device: torch.device, dtype: torch.dtype
) -> None:
    system = tridiagonal_system(3, size=size, device=device, dtype=dtype)

    solution = solve(*system, adjoint=True)

    tolerance = rounding_tolerance(dtype)
    torch.testing.assert_close(
        solution, solve_dense_transposed(*system), rtol=tolerance, atol=tolerance
    )


@pytest.mark.parametrize("size", [1, 2, 3, 6, 8, 13, 64, 100])
def test_every_number_of_reduction_levels_matches_the_dense_solves(
    size: int, device: torch.device, dtype: torch.dtype
) -> None:
    system = tridiagonal_system(3, size=size, device=device, dtype=dtype)
    references = {False: solve_dense(*system), True: solve_dense_transposed(*system)}

    tolerance = rounding_tolerance(dtype)
    for levels in range((size - 1).bit_length() + 1):
        factorization = factored(system, levels=levels)
        assert factorization.reductions.shape[0] == levels
        for adjoint, reference in references.items():
            solution = solve_factored_tridiagonal(
                factorization, system[3], adjoint=adjoint
            )
            torch.testing.assert_close(
                solution, reference, rtol=tolerance, atol=tolerance
            )


@pytest.mark.parametrize("adjoint", [False, True])
def test_solve_equals_the_solver_on_the_matrices_of_an_implicit_step(
    adjoint: bool, device: torch.device, dtype: torch.dtype
) -> None:
    # I - dt A with the upwind generator A, the matrix of an HJB step, whose
    # transpose is that of the Fokker-Planck step.
    coefficients = upwind_coefficients(4, 3, size=65, device=device, dtype=dtype)
    lower, diagonal, upper = upwind_generator(*coefficients, spacing=0.1)
    matrix = (-0.05 * lower, 1.0 - 0.05 * diagonal, -0.05 * upper)
    rhs = tridiagonal_system(4, 3, size=65, device=device, dtype=dtype)[3]

    solution = solve(*matrix, rhs, adjoint=adjoint)

    tolerance = rounding_tolerance(dtype)
    torch.testing.assert_close(
        solution,
        solve_tridiagonal(*matrix, rhs, adjoint=adjoint),
        rtol=tolerance,
        atol=tolerance,
    )


def test_one_factorization_serves_many_right_hand_sides_and_both_matrices() -> None:
    lower, diagonal, upper, _ = tridiagonal_system(4, size=33)
    factorization = factor_tridiagonal(lower, diagonal, upper)
    factors = (factorization.reductions.clone(), factorization.thomas.clone())

    for seed in range(3):
        rhs = tridiagonal_system(4, size=33, seed=seed + 1)[3]
        for adjoint in (False, True):
            torch.testing.assert_close(
                solve_factored_tridiagonal(factorization, rhs, adjoint=adjoint),
                solve_tridiagonal(lower, diagonal, upper, rhs, adjoint=adjoint),
                rtol=1e-12,
                atol=1e-13,
            )

    assert torch.equal(factorization.reductions, factors[0])
    assert torch.equal(factorization.thomas, factors[1])


@pytest.mark.parametrize("levels", [0, 2, 5])
def test_the_two_solves_are_adjoint_to_each_other(levels: int) -> None:
    # <y, A^{-1} d> = <A^{-T} y, d> for every pair of vectors.
    system = tridiagonal_system(4, size=24)
    other = tridiagonal_system(4, size=24, seed=1)[3]
    factorization = factored(system, levels=min(levels, 5))

    left = (other * solve_factored_tridiagonal(factorization, system[3])).sum(dim=-1)
    right = (
        solve_factored_tridiagonal(factorization, other, adjoint=True) * system[3]
    ).sum(dim=-1)

    torch.testing.assert_close(left, right, rtol=1e-12, atol=1e-13)


def test_adjoint_solve_differs_from_the_plain_solve() -> None:
    system = tridiagonal_system(size=9)

    plain = solve(*system)
    adjoint = solve(*system, adjoint=True)

    assert not torch.allclose(plain, adjoint)


@given(
    size=st.integers(min_value=1, max_value=40),
    systems=st.integers(min_value=1, max_value=4),
    seed=st.integers(min_value=0, max_value=2**16),
    adjoint=st.booleans(),
)
def test_residual_is_small_for_diagonally_dominant_systems(
    size: int, systems: int, seed: int, adjoint: bool
) -> None:
    lower, diagonal, upper, rhs = tridiagonal_system(systems, size=size, seed=seed)

    solution = solve(lower, diagonal, upper, rhs, adjoint=adjoint)

    dense = dense_tridiagonal(lower, diagonal, upper)
    matrix = dense.mT if adjoint else dense
    residual = (matrix @ solution.unsqueeze(-1)).squeeze(-1) - rhs
    assert float(residual.abs().max()) <= 1e-12


# Shapes, dtypes and edge cases.


def test_half_precision_is_factored_in_float32_and_rounded_back(
    half_dtype: torch.dtype,
) -> None:
    system = tridiagonal_system(3, size=17, dtype=half_dtype)
    single = tuple(tensor.to(torch.float32) for tensor in system)

    factorization = factor_tridiagonal(*system[:3])
    solution = solve_factored_tridiagonal(factorization, system[3])

    assert factorization.thomas.dtype == torch.float32
    assert factorization.reductions.dtype == torch.float32
    assert solution.dtype == half_dtype
    assert torch.equal(solution, solve(*single).to(half_dtype))


def test_solve_preserves_device_and_dtype(
    device: torch.device, dtype: torch.dtype
) -> None:
    system = tridiagonal_system(2, size=9, device=device, dtype=dtype)

    factorization = factor_tridiagonal(*system[:3])
    solution = solve_factored_tridiagonal(factorization, system[3])

    for tensor in (factorization.reductions, factorization.thomas, solution):
        assert tensor.device == system[0].device
        assert tensor.dtype == dtype


@pytest.mark.parametrize("batch", [(), (1,), (4,), (2, 3), (2, 1, 3)])
@pytest.mark.parametrize("adjoint", [False, True])
def test_batched_solve_equals_looped_solves(
    batch: tuple[int, ...], adjoint: bool
) -> None:
    system = tridiagonal_system(*batch, size=20)
    flat = [tensor.reshape(-1, 20) for tensor in system]

    batched = solve(*system, adjoint=adjoint)
    looped = torch.stack(
        [
            solve(*(tensor[index] for tensor in flat), adjoint=adjoint)
            for index in range(flat[0].shape[0])
        ]
    ).reshape(*batch, 20)

    torch.testing.assert_close(batched, looped, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("adjoint", [False, True])
def test_one_matrix_broadcasts_over_many_right_hand_sides(adjoint: bool) -> None:
    lower, diagonal, upper, _ = tridiagonal_system(size=20)
    rhs = tridiagonal_system(6, 5, size=20)[3]
    factorization = factor_tridiagonal(lower, diagonal, upper)

    solution = solve_factored_tridiagonal(factorization, rhs, adjoint=adjoint)

    assert solution.shape == (6, 5, 20)
    torch.testing.assert_close(
        solution,
        solve_tridiagonal(lower, diagonal, upper, rhs, adjoint=adjoint),
        rtol=1e-12,
        atol=1e-13,
    )


@pytest.mark.parametrize("adjoint", [False, True])
def test_batch_dimensions_of_the_inputs_broadcast_against_each_other(
    adjoint: bool,
) -> None:
    lower = tridiagonal_system(3, size=12)[0]
    diagonal = 4.0 + tridiagonal_system(2, 1, size=12, seed=1)[1]
    upper = tridiagonal_system(size=12, seed=2)[2]
    rhs = tridiagonal_system(4, 1, 3, size=12, seed=3)[3]

    solution = solve(lower, diagonal, upper, rhs, adjoint=adjoint)

    assert solution.shape == (4, 2, 3, 12)
    torch.testing.assert_close(
        solution,
        solve_tridiagonal(lower, diagonal, upper, rhs, adjoint=adjoint),
        rtol=1e-12,
        atol=1e-13,
    )


def test_many_matrices_broadcast_over_one_right_hand_side() -> None:
    lower, diagonal, upper, _ = tridiagonal_system(5, size=12)
    rhs = tridiagonal_system(size=12, seed=1)[3]

    solution = solve(lower, diagonal, upper, rhs)

    assert solution.shape == (5, 12)
    torch.testing.assert_close(
        solution, solve_dense(lower, diagonal, upper, rhs), rtol=1e-12, atol=1e-13
    )


@pytest.mark.parametrize("adjoint", [False, True])
def test_solve_ignores_the_entries_outside_the_matrix(adjoint: bool) -> None:
    lower, diagonal, upper, rhs = tridiagonal_system(3, size=10)
    changed_lower, changed_upper = lower.clone(), upper.clone()
    changed_lower[..., 0] = 7.0
    changed_upper[..., -1] = -5.0

    solution = solve(changed_lower, diagonal, changed_upper, rhs, adjoint=adjoint)

    assert torch.equal(solution, solve(lower, diagonal, upper, rhs, adjoint=adjoint))


def test_empty_system_returns_an_empty_solution() -> None:
    system = tridiagonal_system(3, size=0)

    factorization = factor_tridiagonal(*system[:3])
    solution = solve_factored_tridiagonal(factorization, system[3])

    assert solution.shape == (3, 0)


@pytest.mark.parametrize("adjoint", [False, True])
def test_diagonal_system_divides_the_right_hand_side(adjoint: bool) -> None:
    zeros = torch.zeros(4, 9, dtype=torch.float64)
    diagonal = torch.linspace(1.0, 5.0, 9, dtype=torch.float64).expand(4, 9)
    rhs = tridiagonal_system(4, size=9)[3]

    solution = solve(zeros, diagonal, zeros, rhs, adjoint=adjoint)

    torch.testing.assert_close(solution, rhs / diagonal, rtol=1e-15, atol=0.0)


@pytest.mark.parametrize("batch", [(), (5,), (2, 3)])
def test_factorization_and_solve_leave_their_inputs_unchanged(
    batch: tuple[int, ...],
) -> None:
    system = tridiagonal_system(*batch, size=33)
    copies = [tensor.clone() for tensor in system]

    factorization = factor_tridiagonal(*system[:3])
    for adjoint in (False, True):
        solve_factored_tridiagonal(factorization, system[3], adjoint=adjoint)

    for tensor, copy in zip(system, copies, strict=True):
        assert torch.equal(tensor, copy)
    assert factorization.lower is system[0]
    assert factorization.diagonal is system[1]
    assert factorization.upper is system[2]


@pytest.mark.parametrize("levels", [0, 2, 6])
def test_solution_is_contiguous_and_owns_its_memory(levels: int) -> None:
    system = tridiagonal_system(3, size=40)
    factorization = factored(system, levels=levels)

    solution = solve_factored_tridiagonal(factorization, system[3])

    assert solution.is_contiguous()
    assert solution.untyped_storage().nbytes() == solution.numel() * 8


def test_strided_and_expanded_inputs_match_their_contiguous_copies() -> None:
    lower, diagonal, upper, rhs = tridiagonal_system(4, 3, size=17)
    strided = (
        lower.transpose(0, 1),
        diagonal[:1, :1].expand(3, 4, 17),
        upper.transpose(0, 1),
        rhs.transpose(0, 1),
    )
    copies = tuple(tensor.contiguous() for tensor in strided)

    for adjoint in (False, True):
        assert torch.equal(
            solve(*strided, adjoint=adjoint), solve(*copies, adjoint=adjoint)
        )


def test_repeated_solves_and_gradients_are_bitwise_equal(
    device: torch.device,
) -> None:
    system = [
        tensor.requires_grad_()
        for tensor in tridiagonal_system(6, size=33, device=device)
    ]

    def run() -> tuple[torch.Tensor, ...]:
        solution = solve(*system, adjoint=True)
        return (solution, *torch.autograd.grad(solution.square().sum(), system))

    first, second = run(), run()

    for one, other in zip(first, second, strict=True):
        assert torch.equal(one, other)


# Derivatives.


@pytest.mark.parametrize("size", [1, 2, 5, 8])
@pytest.mark.parametrize("adjoint", [False, True])
def test_gradients_pass_the_first_and_second_order_checks(
    size: int, adjoint: bool
) -> None:
    system = [tensor.requires_grad_() for tensor in tridiagonal_system(2, size=size)]

    def function(*inputs: torch.Tensor) -> torch.Tensor:
        return solve(*inputs, adjoint=adjoint)

    assert gradcheck(function, system)
    assert gradgradcheck(function, system)


@pytest.mark.parametrize("size", [1, 2, 5, 8])
@pytest.mark.parametrize("adjoint", [False, True])
def test_forward_mode_passes_the_first_and_second_order_checks(
    size: int, adjoint: bool
) -> None:
    system = [tensor.requires_grad_() for tensor in tridiagonal_system(2, size=size)]

    def function(*inputs: torch.Tensor) -> torch.Tensor:
        return solve(*inputs, adjoint=adjoint)

    assert gradcheck(function, system, check_forward_ad=True, check_backward_ad=False)
    assert gradgradcheck(function, system, check_fwd_over_rev=True)


@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("levels", [0, 2, 5])
def test_gradients_equal_those_of_the_solver(
    adjoint: bool, levels: int, device: torch.device
) -> None:
    system = [
        tensor.requires_grad_()
        for tensor in tridiagonal_system(3, size=20, device=device)
    ]
    factorization = factored(tuple(system), levels=levels)  # type: ignore[arg-type]

    factored_loss = (
        solve_factored_tridiagonal(factorization, system[3], adjoint=adjoint)
        .square()
        .sum()
    )
    reference_loss = solve_tridiagonal(*system, adjoint=adjoint).square().sum()

    for gradient, reference in zip(
        torch.autograd.grad(factored_loss, system),
        torch.autograd.grad(reference_loss, system),
        strict=True,
    ):
        torch.testing.assert_close(gradient, reference, rtol=1e-11, atol=1e-12)


def test_the_factors_carry_no_derivative() -> None:
    system = [tensor.requires_grad_() for tensor in tridiagonal_system(3, size=20)]

    factorization = factor_tridiagonal(*system[:3])

    assert not factorization.reductions.requires_grad
    assert not factorization.thomas.requires_grad
    assert factorization.diagonal.requires_grad


def test_gradients_reduce_over_broadcast_dimensions() -> None:
    lower, diagonal, upper, _ = (
        tensor.requires_grad_() for tensor in tridiagonal_system(size=9)
    )
    rhs = tridiagonal_system(4, 3, size=9)[3].requires_grad_()

    loss = solve(lower, diagonal, upper, rhs).square().sum()
    gradients = torch.autograd.grad(loss, (lower, diagonal, upper, rhs))

    assert [gradient.shape for gradient in gradients] == [(9,), (9,), (9,), (4, 3, 9)]


@pytest.mark.parametrize("adjoint", [False, True])
def test_ignored_entries_receive_zero_gradient(adjoint: bool) -> None:
    system = [tensor.requires_grad_() for tensor in tridiagonal_system(3, size=9)]

    loss = solve(*system, adjoint=adjoint).square().sum()
    lower_gradient, _, upper_gradient, _ = torch.autograd.grad(loss, system)

    assert torch.equal(lower_gradient[..., 0], torch.zeros(3, dtype=torch.float64))
    assert torch.equal(upper_gradient[..., -1], torch.zeros(3, dtype=torch.float64))


def test_only_requested_gradients_are_computed() -> None:
    lower, diagonal, upper, rhs = tridiagonal_system(3, size=9)
    rhs.requires_grad_()

    (gradient,) = torch.autograd.grad(solve(lower, diagonal, upper, rhs).sum(), rhs)

    # The gradient in the right-hand side is the adjoint solve of ones.
    torch.testing.assert_close(
        gradient,
        solve_tridiagonal(lower, diagonal, upper, torch.ones_like(rhs), adjoint=True),
        rtol=1e-12,
        atol=1e-13,
    )


def test_func_grad_equals_backward() -> None:
    system = tridiagonal_system(3, size=12)

    def loss(*inputs: torch.Tensor) -> torch.Tensor:
        return solve(*inputs, adjoint=True).square().sum()

    functional = torch.func.grad(loss, argnums=(0, 1, 2, 3))(*system)
    leaves = [tensor.clone().requires_grad_() for tensor in system]
    reference = torch.autograd.grad(loss(*leaves), leaves)

    for gradient, expected in zip(functional, reference, strict=True):
        torch.testing.assert_close(gradient, expected, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_jvp_with_respect_to_one_input_equals_that_of_the_solver(
    adjoint: bool, index: int
) -> None:
    system = tridiagonal_system(3, size=12)
    tangent = tridiagonal_system(3, size=12, seed=1)[index]

    def partial(solver: Callable[..., torch.Tensor]) -> torch.Tensor:
        def function(value: torch.Tensor) -> torch.Tensor:
            inputs = list(system)
            inputs[index] = value
            return solver(*inputs, adjoint=adjoint)

        result: torch.Tensor = torch.func.jvp(function, (system[index],), (tangent,))[1]
        return result

    torch.testing.assert_close(
        partial(solve), partial(solve_tridiagonal), rtol=1e-11, atol=1e-12
    )


def test_jvp_without_any_tangent_returns_none() -> None:
    import torch.autograd.forward_ad as forward_ad

    system = tridiagonal_system(3, size=9)

    with forward_ad.dual_level():
        solution = solve(*system)
        tangent = forward_ad.unpack_dual(solution).tangent  # type: ignore[no-untyped-call]

    assert tangent is None


def test_half_precision_gradients_keep_the_input_dtype(
    half_dtype: torch.dtype,
) -> None:
    system = [
        tensor.requires_grad_()
        for tensor in tridiagonal_system(2, size=9, dtype=half_dtype)
    ]

    gradients = torch.autograd.grad(solve(*system).sum(), system)

    assert all(gradient.dtype == half_dtype for gradient in gradients)


# `torch.func.vmap`.


@pytest.mark.parametrize("adjoint", [False, True])
def test_vmap_equals_the_batched_solve(adjoint: bool) -> None:
    system = tridiagonal_system(5, 3, size=17)

    def function(*inputs: torch.Tensor) -> torch.Tensor:
        return solve(*inputs, adjoint=adjoint)

    torch.testing.assert_close(
        torch.func.vmap(function)(*system), function(*system), rtol=1e-12, atol=1e-13
    )


@pytest.mark.parametrize("adjoint", [False, True])
def test_vmap_over_the_right_hand_side_of_one_factorization(adjoint: bool) -> None:
    lower, diagonal, upper, _ = tridiagonal_system(3, size=17)
    rhs = tridiagonal_system(5, 3, size=17, seed=1)[3]
    factorization = factor_tridiagonal(lower, diagonal, upper)

    mapped = torch.func.vmap(
        lambda vector: solve_factored_tridiagonal(
            factorization, vector, adjoint=adjoint
        )
    )(rhs)

    torch.testing.assert_close(
        mapped,
        solve_tridiagonal(lower, diagonal, upper, rhs, adjoint=adjoint),
        rtol=1e-12,
        atol=1e-13,
    )


def test_vmap_over_the_matrices_with_one_right_hand_side() -> None:
    lower, diagonal, upper, _ = tridiagonal_system(5, 3, size=17)
    rhs = tridiagonal_system(size=17, seed=1)[3]

    mapped = torch.func.vmap(
        lambda below, centre, above: solve(below, centre, above, rhs)
    )(lower, diagonal, upper)

    torch.testing.assert_close(
        mapped,
        solve_tridiagonal(lower, diagonal, upper, rhs),
        rtol=1e-12,
        atol=1e-13,
    )


def test_vmap_over_a_right_hand_side_with_more_batch_dimensions() -> None:
    lower, diagonal, upper, _ = tridiagonal_system(3, size=17)
    rhs = tridiagonal_system(5, 2, 3, size=17, seed=1)[3]

    def function(vector: torch.Tensor) -> torch.Tensor:
        return solve(lower, diagonal, upper, vector, adjoint=True)

    torch.testing.assert_close(
        torch.func.vmap(function)(rhs),
        solve_tridiagonal(lower, diagonal, upper, rhs, adjoint=True),
        rtol=1e-12,
        atol=1e-13,
    )


def test_vmap_over_a_dimension_other_than_the_first() -> None:
    system = tridiagonal_system(4, 5, size=17)

    mapped = torch.func.vmap(solve, in_dims=1, out_dims=1)(*system)

    torch.testing.assert_close(
        mapped, solve_tridiagonal(*system), rtol=1e-12, atol=1e-13
    )


def test_nested_vmap_equals_the_batched_solve() -> None:
    system = tridiagonal_system(4, 3, 2, size=9)

    nested = torch.func.vmap(torch.func.vmap(solve))(*system)

    torch.testing.assert_close(
        nested, solve_tridiagonal(*system), rtol=1e-12, atol=1e-13
    )


def test_vmap_of_a_jacobian_equals_the_looped_jacobians() -> None:
    system = tridiagonal_system(3, size=6)

    def in_the_diagonal(
        lower: torch.Tensor,
        diagonal: torch.Tensor,
        upper: torch.Tensor,
        rhs: torch.Tensor,
    ) -> torch.Tensor:
        jacobian: torch.Tensor = torch.func.jacrev(
            lambda centre: solve(lower, centre, upper, rhs, adjoint=True)
        )(diagonal)
        return jacobian

    mapped = torch.func.vmap(in_the_diagonal)(*system)
    looped = torch.stack(
        [in_the_diagonal(*(tensor[index] for tensor in system)) for index in range(3)]
    )

    torch.testing.assert_close(mapped, looped, rtol=1e-11, atol=1e-12)


# Budgets.


def test_factorization_and_solves_never_synchronise(
    host_sync_counter: HostSyncCounter,
) -> None:
    system = [tensor.requires_grad_() for tensor in tridiagonal_system(4, size=33)]
    detached = tuple(tensor.detach() for tensor in system)

    with host_sync_counter() as syncs:
        for adjoint in (False, True):
            solution = solve(*system, adjoint=adjoint)
            torch.autograd.grad(solution.sum(), system)
            torch.func.jvp(
                lambda *inputs, adjoint=adjoint: solve(*inputs, adjoint=adjoint),
                detached,
                detached,
            )

    assert syncs == []


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype")
def test_cuda_factorization_and_solves_have_no_synchronising_operator() -> None:
    system = [
        tensor.requires_grad_()
        for tensor in tridiagonal_system(64, size=201, device="cuda")
    ]
    torch.autograd.grad(solve(*system).sum(), system)
    torch.cuda.synchronize()

    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        for adjoint in (False, True):
            torch.autograd.grad(solve(*system, adjoint=adjoint).sum(), system)
    finally:
        torch.cuda.set_sync_debug_mode(previous)


@pytest.mark.parametrize(("small", "large"), [(9, 17), (17, 33), (33, 65)])
@pytest.mark.parametrize("adjoint", [False, True])
def test_a_reduction_level_costs_two_operations_per_solve(
    small: int, large: int, adjoint: bool, operation_counter: OperationCounter
) -> None:
    counts = []
    for size in (small, large):
        system = tridiagonal_system(3, size=size)
        factorization = factored(system, levels=(size - 1).bit_length())
        with operation_counter() as operations:
            solve_factored_tridiagonal(factorization, system[3], adjoint=adjoint)
        counts.append(len(operations))

    # Both systems are reduced fully, and the larger one has one level more.
    # The solver takes eight operations for it.
    assert counts[1] - counts[0] == 2


@pytest.mark.parametrize("levels", [0, 2])
@pytest.mark.parametrize("adjoint", [False, True])
def test_a_thomas_row_costs_two_operations_per_solve(
    levels: int, adjoint: bool, operation_counter: OperationCounter
) -> None:
    counts = []
    for rows in (10, 30):
        system = tridiagonal_system(3, size=rows << levels)
        factorization = factored(system, levels=levels)
        with operation_counter() as operations:
            solve_factored_tridiagonal(factorization, system[3], adjoint=adjoint)
        counts.append(len(operations))

    # The solver takes four.
    assert counts[1] - counts[0] == 2 * 20


@pytest.mark.parametrize(
    ("size", "levels"), [(1, 0), (64, 0), (401, 0), (401, 3), (401, 7), (401, 9)]
)
def test_operation_counts_stay_within_their_budgets(
    size: int, levels: int, operation_counter: OperationCounter
) -> None:
    system = tridiagonal_system(5, size=size)
    rows = rows_of(size, levels)

    with operation_counter() as factorization_operations:
        factorization = factored(system, levels=levels)
    counts = []
    for adjoint in (False, True):
        with operation_counter() as operations:
            solve_factored_tridiagonal(factorization, system[3], adjoint=adjoint)
        counts.append(len(operations))

    # Six operations set the buffers of a solve up, scale them and copy the
    # solution out. A factorisation takes thirteen per level and three per
    # row, once.
    assert counts[0] == counts[1]
    assert counts[0] <= 6 + 2 * levels + 2 * rows
    assert len(factorization_operations) <= 17 + 13 * levels + 3 * rows


def test_backward_and_jvp_add_one_solve_and_a_few_operations(
    operation_counter: OperationCounter,
) -> None:
    system = [tensor.requires_grad_() for tensor in tridiagonal_system(5, size=65)]
    detached = tuple(tensor.detach() for tensor in system)
    with operation_counter() as factorization:
        factors = factor_tridiagonal(*detached[:3])
    with operation_counter() as forward:
        solve_factored_tridiagonal(factors, detached[3])

    with operation_counter() as reverse:
        torch.autograd.grad(solve(*system).sum(), system)
    with operation_counter() as tangent:
        torch.func.jvp(solve, detached, detached)

    # Neither derivative factors the matrix again.
    budget = len(factorization) + 2 * len(forward) + 16
    assert len(reverse) <= budget
    assert len(tangent) <= budget


@pytest.mark.parametrize(
    ("size", "levels"), [(64, 0), (401, 0), (400, 3), (401, 3), (256, 8)]
)
def test_a_factorization_holds_two_arrays_per_level_and_three_more(
    size: int, levels: int
) -> None:
    system = tridiagonal_system(5, size=size)
    padded = size if rows_of(size, levels) == 0 else rows_of(size, levels) << levels

    factorization = factored(system, levels=levels)

    assert factorization.reductions.shape == (levels, 2, size, 5)
    assert factorization.thomas.numel() == 3 * padded * 5


@pytest.mark.parametrize("levels", [0, 3, 9])
@pytest.mark.parametrize("adjoint", [False, True])
def test_memory_of_a_solve_stays_within_two_buffers_and_the_solution(
    levels: int, adjoint: bool
) -> None:
    systems, size = 64, 401
    system = tridiagonal_system(systems, size=size)
    factorization = factored(system, levels=levels)
    extent = size + (1 << levels) + (1 << levels >> 1)
    buffers = 2 if levels else 1

    with MemoryRecorder() as memory:
        solution = solve_factored_tridiagonal(factorization, system[3], adjoint=adjoint)

    # The solver holds three arrays per buffer, a solve with factors one.
    assert memory.max_memory_allocated <= 8 * systems * (extent * buffers + size)
    assert memory.memory_allocated == solution.numel() * 8


# Validation.


def test_factorization_rejects_integer_tensors() -> None:
    ones = torch.ones(4, dtype=torch.int64)

    with pytest.raises(TypeError, match="floating-point"):
        factor_tridiagonal(ones, ones, ones)


def test_factorization_rejects_different_system_sizes() -> None:
    ones = torch.ones(4, dtype=torch.float64)

    with pytest.raises(ValueError, match="one system size"):
        factor_tridiagonal(ones, torch.ones(5, dtype=torch.float64), ones)


def test_factorization_rejects_batch_shapes_that_do_not_broadcast() -> None:
    lower = torch.ones(2, 4, dtype=torch.float64)
    diagonal = torch.ones(3, 4, dtype=torch.float64)

    with pytest.raises(ValueError, match="do not broadcast"):
        factor_tridiagonal(lower, diagonal, lower)


def test_solve_rejects_a_right_hand_side_of_another_dtype() -> None:
    factorization = factor_tridiagonal(*tridiagonal_system(size=4)[:3])

    with pytest.raises(TypeError, match="dtype"):
        solve_factored_tridiagonal(factorization, torch.ones(4, dtype=torch.float32))


def test_solve_rejects_a_right_hand_side_of_another_size() -> None:
    factorization = factor_tridiagonal(*tridiagonal_system(size=4)[:3])

    with pytest.raises(ValueError, match="one system size"):
        solve_factored_tridiagonal(factorization, torch.ones(5, dtype=torch.float64))


def test_solve_rejects_a_batch_shape_that_does_not_broadcast() -> None:
    factorization = factor_tridiagonal(*tridiagonal_system(3, size=4)[:3])

    with pytest.raises(ValueError, match="do not broadcast"):
        solve_factored_tridiagonal(factorization, torch.ones(2, 4, dtype=torch.float64))
