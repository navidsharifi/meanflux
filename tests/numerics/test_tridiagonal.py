"""Tests for `meanflux.numerics.tridiagonal`."""

from collections.abc import Callable, Iterator
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from torch.autograd import gradcheck, gradgradcheck

from meanflux.numerics import solve_tridiagonal
from meanflux.numerics.tridiagonal import (
    _reduction_levels,
    _solve,
    _target_systems,
    _TridiagonalSolve,
)
from tests.fixture_types import HostSyncCounter, OperationCounter
from tests.oracles import (
    dense_tridiagonal,
    solve_dense,
    solve_thomas,
    tridiagonal_system,
)
from tests.tolerances import rounding_tolerance

SIZES = (1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 64, 401)


@pytest.mark.parametrize("size", SIZES)
def test_matches_dense_solve(
    size: int, device: torch.device, dtype: torch.dtype
) -> None:
    system = tridiagonal_system(3, size=size, device=device, dtype=dtype)

    solution = solve_tridiagonal(*system)

    tolerance = rounding_tolerance(dtype)
    torch.testing.assert_close(
        solution, solve_dense(*system), rtol=tolerance, atol=tolerance
    )


@pytest.mark.parametrize("size", [1, 2, 3, 6, 8, 13, 64, 100])
def test_every_number_of_reduction_levels_matches_dense_solve(
    size: int, device: torch.device, dtype: torch.dtype
) -> None:
    system = tridiagonal_system(3, size=size, device=device, dtype=dtype)
    reference = solve_dense(*system)

    tolerance = rounding_tolerance(dtype)
    for levels in range((size - 1).bit_length() + 1):
        torch.testing.assert_close(
            _solve(*system, levels=levels), reference, rtol=tolerance, atol=tolerance
        )


def test_reduction_stops_once_the_device_is_occupied() -> None:
    cpu = torch.device("cpu")
    target = _target_systems("cpu", None)

    assert _reduction_levels(401, 1, cpu) == 9
    assert _reduction_levels(401, target, cpu) == 0
    assert _reduction_levels(401, 10 * target, cpu) == 0
    assert _reduction_levels(401, target // 4, cpu) == 2
    assert _reduction_levels(401, target // 4 + 1, cpu) == 2
    assert _reduction_levels(1, 1, cpu) == 0


def test_gpu_target_reads_the_multiprocessor_count() -> None:
    properties = SimpleNamespace(multi_processor_count=20)
    _target_systems.cache_clear()
    try:
        with patch.object(torch.cuda, "get_device_properties", return_value=properties):
            assert _target_systems("cuda", 7) == 1024 * 20
    finally:
        _target_systems.cache_clear()


@pytest.mark.gpu
def test_gpu_target_scales_with_the_multiprocessors() -> None:
    properties = torch.cuda.get_device_properties(0)

    assert _target_systems("cuda", 0) == 1024 * properties.multi_processor_count


def test_large_batch_takes_the_hybrid_path_and_stays_accurate(
    device: torch.device,
) -> None:
    systems = _target_systems(device.type, device.index) // 2
    system = tridiagonal_system(systems, size=37, device=device)

    assert 0 < _reduction_levels(37, systems, device) < 6
    torch.testing.assert_close(solve_tridiagonal(*system), solve_thomas(*system))


def test_matches_thomas_on_a_large_grid(device: torch.device) -> None:
    system = tridiagonal_system(2, size=4097, device=device)

    torch.testing.assert_close(solve_tridiagonal(*system), solve_thomas(*system))


def test_half_precision_is_solved_in_float32_and_rounded_back(
    half_dtype: torch.dtype, device: torch.device
) -> None:
    system = tridiagonal_system(3, size=65, device=device, dtype=half_dtype)

    solution = solve_tridiagonal(*system)

    assert solution.dtype == half_dtype
    reference = solve_dense(*(tensor.float() for tensor in system))
    rounding = 2.0 * torch.finfo(half_dtype).eps
    torch.testing.assert_close(
        solution.float(), reference, rtol=rounding, atol=rounding
    )


def test_half_precision_gradients_keep_the_input_dtype(
    half_dtype: torch.dtype,
) -> None:
    system = [
        tensor.requires_grad_()
        for tensor in tridiagonal_system(2, size=9, dtype=half_dtype)
    ]

    solve_tridiagonal(*system).float().sum().backward()

    assert all(
        tensor.grad is not None
        and tensor.grad.dtype == half_dtype
        and bool(tensor.grad.isfinite().all())
        for tensor in system
    )


def test_preserves_device_and_dtype(device: torch.device, dtype: torch.dtype) -> None:
    solution = solve_tridiagonal(
        *tridiagonal_system(size=5, device=device, dtype=dtype)
    )

    assert solution.device.type == device.type
    assert solution.dtype == dtype


@pytest.mark.parametrize("batch", [(), (1,), (4,), (2, 3), (2, 1, 3)])
def test_batched_solve_equals_looped_solves(batch: tuple[int, ...]) -> None:
    system = tridiagonal_system(*batch, size=33)

    batched = solve_tridiagonal(*system)
    flat = [tensor.reshape(-1, 33) for tensor in system]
    looped = torch.stack(
        [
            solve_tridiagonal(*(tensor[k] for tensor in flat))
            for k in range(len(flat[0]))
        ]
    )

    torch.testing.assert_close(
        batched, looped.reshape(*batch, 33), rtol=1e-13, atol=1e-13
    )


def test_one_matrix_broadcasts_over_many_right_hand_sides() -> None:
    lower, diagonal, upper, _ = tridiagonal_system(size=9)
    rhs = torch.randn(4, 3, 9, dtype=torch.float64)

    solution = solve_tridiagonal(lower, diagonal, upper, rhs)

    assert solution.shape == (4, 3, 9)
    torch.testing.assert_close(solution, solve_dense(lower, diagonal, upper, rhs))


def test_batch_dimensions_of_the_inputs_broadcast_against_each_other() -> None:
    lower, diagonal, upper, _ = tridiagonal_system(2, 1, size=6)
    rhs = torch.randn(1, 3, 6, dtype=torch.float64)

    solution = solve_tridiagonal(lower, diagonal, upper, rhs)

    assert solution.shape == (2, 3, 6)
    torch.testing.assert_close(solution, solve_dense(lower, diagonal, upper, rhs))


def test_ignores_the_entries_outside_the_matrix() -> None:
    lower, diagonal, upper, rhs = tridiagonal_system(2, size=6)
    noisy_lower, noisy_upper = lower.clone(), upper.clone()
    noisy_lower[..., 0] = 1e3
    noisy_upper[..., -1] = -1e3

    noisy = solve_tridiagonal(noisy_lower, diagonal, noisy_upper, rhs)

    assert torch.equal(noisy, solve_tridiagonal(lower, diagonal, upper, rhs))


def test_empty_system_returns_an_empty_solution() -> None:
    empty = torch.empty(2, 3, 0, dtype=torch.float64)

    solution = solve_tridiagonal(empty, empty, empty, empty)

    assert solution.shape == (2, 3, 0)


def test_diagonal_system_divides_the_right_hand_side() -> None:
    diagonal = torch.tensor([2.0, 4.0, 8.0], dtype=torch.float64)
    rhs = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64)
    zeros = torch.zeros_like(diagonal)

    solution = solve_tridiagonal(zeros, diagonal, zeros, rhs)

    assert torch.equal(solution, rhs / diagonal)


@given(
    size=st.integers(min_value=1, max_value=300),
    batch=st.integers(min_value=1, max_value=4),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_residual_is_small_for_diagonally_dominant_systems(
    size: int, batch: int, seed: int
) -> None:
    lower, diagonal, upper, rhs = tridiagonal_system(batch, size=size, seed=seed)

    solution = solve_tridiagonal(lower, diagonal, upper, rhs)

    residual = diagonal * solution - rhs
    residual[..., 1:] += lower[..., 1:] * solution[..., :-1]
    residual[..., :-1] += upper[..., :-1] * solution[..., 1:]
    assert residual.abs().max() <= 1e-12 * (1 + rhs.abs().max())


@pytest.mark.parametrize("size", [1, 2, 5, 8])
def test_gradients_match_finite_differences(size: int) -> None:
    system = [tensor.requires_grad_() for tensor in tridiagonal_system(2, size=size)]

    assert gradcheck(solve_tridiagonal, system)
    assert gradgradcheck(solve_tridiagonal, system)


def test_gradients_reduce_over_broadcast_dimensions() -> None:
    lower, diagonal, upper, _ = tridiagonal_system(size=5)
    rhs = torch.randn(3, 5, dtype=torch.float64)
    inputs = [tensor.requires_grad_() for tensor in (lower, diagonal, upper, rhs)]

    assert gradcheck(solve_tridiagonal, inputs)
    solve_tridiagonal(*inputs).sum().backward()
    assert all(
        tensor.grad is not None and tensor.grad.shape == tensor.shape
        for tensor in inputs
    )


def test_gradients_match_the_dense_solve(device: torch.device) -> None:
    system = tridiagonal_system(2, size=11, device=device)
    weights = torch.randn(2, 11, dtype=torch.float64, device=device)
    ours = [tensor.clone().requires_grad_() for tensor in system]
    dense = [tensor.clone().requires_grad_() for tensor in system]

    (solve_tridiagonal(*ours) * weights).sum().backward()
    (solve_dense(*dense) * weights).sum().backward()

    for mine, reference in zip(ours, dense, strict=True):
        torch.testing.assert_close(mine.grad, reference.grad)


def test_ignored_entries_receive_zero_gradient() -> None:
    lower, diagonal, upper, rhs = (
        tensor.requires_grad_() for tensor in tridiagonal_system(size=6)
    )

    solve_tridiagonal(lower, diagonal, upper, rhs).sum().backward()

    assert lower.grad is not None
    assert upper.grad is not None
    assert lower.grad[0] == 0
    assert upper.grad[-1] == 0


def test_only_requested_gradients_are_computed() -> None:
    lower, diagonal, upper, rhs = tridiagonal_system(size=6)
    rhs.requires_grad_()

    solve_tridiagonal(lower, diagonal, upper, rhs).sum().backward()

    assert rhs.grad is not None
    assert lower.grad is None
    assert diagonal.grad is None


def test_vmap_equals_the_batched_solve() -> None:
    system = tridiagonal_system(4, size=10)

    mapped = torch.func.vmap(solve_tridiagonal)(*system)

    torch.testing.assert_close(mapped, solve_dense(*system))


def test_vmap_over_the_right_hand_side_only() -> None:
    lower, diagonal, upper, _ = tridiagonal_system(size=10)
    rhs = torch.randn(5, 10, dtype=torch.float64)

    mapped = torch.func.vmap(solve_tridiagonal, in_dims=(None, None, None, 0))(
        lower, diagonal, upper, rhs
    )

    torch.testing.assert_close(mapped, solve_dense(lower, diagonal, upper, rhs))


def test_vmap_of_the_gradient_over_the_right_hand_side() -> None:
    lower, diagonal, upper, _ = tridiagonal_system(size=10)
    rhs = torch.randn(5, 10, dtype=torch.float64)

    def loss(diagonal: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        return solve_tridiagonal(lower, diagonal, upper, rhs).square().sum()

    mapped = torch.func.vmap(torch.func.grad(loss), in_dims=(None, 0))(diagonal, rhs)
    looped = torch.stack([torch.func.grad(loss)(diagonal, row) for row in rhs])

    torch.testing.assert_close(mapped, looped)


def test_func_grad_equals_backward() -> None:
    lower, diagonal, upper, rhs = tridiagonal_system(size=7)

    def loss(diagonal: torch.Tensor) -> torch.Tensor:
        return solve_tridiagonal(lower, diagonal, upper, rhs).square().sum()

    functional = torch.func.grad(loss)(diagonal)
    leaf = diagonal.clone().requires_grad_()
    loss(leaf).backward()

    torch.testing.assert_close(functional, leaf.grad)


def test_forward_and_backward_never_synchronise(
    host_sync_counter: HostSyncCounter,
) -> None:
    system = [tensor.requires_grad_() for tensor in tridiagonal_system(3, size=65)]

    with host_sync_counter() as syncs:
        solve_tridiagonal(*system).sum().backward()

    assert syncs == []


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype")
def test_cuda_solve_has_no_synchronising_operator() -> None:
    system = [
        tensor.requires_grad_()
        for tensor in tridiagonal_system(3, size=65, device="cuda")
    ]
    solve_tridiagonal(*system).sum().backward()
    torch.cuda.synchronize()

    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        solve_tridiagonal(*system).sum().backward()
    finally:
        torch.cuda.set_sync_debug_mode(previous)


def test_rejects_integer_tensors() -> None:
    ones = torch.ones(3, dtype=torch.int64)

    with pytest.raises(TypeError, match="floating-point"):
        solve_tridiagonal(ones, ones, ones, ones)


def test_rejects_mixed_dtypes() -> None:
    lower, diagonal, upper, rhs = tridiagonal_system(size=3)

    with pytest.raises(TypeError, match="one dtype"):
        solve_tridiagonal(lower, diagonal.float(), upper, rhs)


def test_rejects_mixed_devices() -> None:
    lower, diagonal, upper, rhs = tridiagonal_system(size=3)

    with pytest.raises(ValueError, match="one device"):
        solve_tridiagonal(lower, diagonal.to("meta"), upper, rhs)


def test_rejects_scalars() -> None:
    scalar = torch.tensor(1.0, dtype=torch.float64)

    with pytest.raises(ValueError, match="scalar"):
        solve_tridiagonal(scalar, scalar, scalar, scalar)


def test_rejects_different_system_sizes() -> None:
    lower, diagonal, upper, rhs = tridiagonal_system(size=4)

    with pytest.raises(ValueError, match="system size"):
        solve_tridiagonal(lower, diagonal, upper, rhs[..., :3])


def test_rejects_batch_shapes_that_do_not_broadcast() -> None:
    lower, diagonal, upper, _ = tridiagonal_system(2, size=4)
    rhs = torch.randn(3, 4, dtype=torch.float64)

    with pytest.raises(ValueError, match="broadcast"):
        solve_tridiagonal(lower, diagonal, upper, rhs)


# The solve works in place on its own buffers. These tests pin what a caller
# can rely on: the inputs are untouched, and the solution is an ordinary
# contiguous tensor that owns its memory.


@pytest.mark.parametrize("batch", [(), (5,), (2, 3)])
def test_solve_leaves_its_inputs_unchanged(
    batch: tuple[int, ...], device: torch.device
) -> None:
    system = [
        tensor.requires_grad_()
        for tensor in tridiagonal_system(*batch, size=33, device=device)
    ]
    copies = [tensor.detach().clone() for tensor in system]
    versions = [tensor._version for tensor in system]

    solve_tridiagonal(*system).sum().backward()
    torch.func.jvp(solve_tridiagonal, tuple(copies), tuple(copies))

    for tensor, copy, version in zip(system, copies, versions, strict=True):
        assert torch.equal(tensor.detach(), copy)
        assert tensor._version == version


@pytest.mark.parametrize(
    ("batch", "size", "levels"),
    [((), 9, 0), ((), 9, 4), ((4,), 10, 0), ((4,), 10, 2), ((2, 3), 17, 5)],
)
def test_solution_is_contiguous_and_owns_its_memory(
    batch: tuple[int, ...], size: int, levels: int, device: torch.device
) -> None:
    system = tridiagonal_system(*batch, size=size, device=device)

    solution = _solve(*system, levels=levels)

    assert solution.shape == (*batch, size)
    assert solution.is_contiguous()
    assert solution._base is None
    addresses = {tensor.untyped_storage().data_ptr() for tensor in system}
    assert solution.untyped_storage().data_ptr() not in addresses
    assert solution.untyped_storage().nbytes() == solution.numel() * 8


def test_modifying_the_solution_before_differentiation_is_an_error() -> None:
    lower, diagonal, upper, rhs = tridiagonal_system(3, size=12)
    rhs.requires_grad_()
    solution = solve_tridiagonal(lower, diagonal, upper, rhs)

    # The backward pass reads the solution, so autograd refuses a changed
    # one instead of returning a wrong gradient.
    loss = solution.mul_(2.0).sum()

    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()


def test_strided_and_expanded_inputs_match_their_contiguous_copies(
    device: torch.device,
) -> None:
    lower, diagonal, upper, rhs = tridiagonal_system(6, 40, size=4, device=device)
    # Transposed, sliced with a step, and expanded without memory.
    lower, diagonal, upper = (
        tensor.transpose(0, 1)[::2] for tensor in (lower, diagonal, upper)
    )
    shared = rhs[0, :1].expand(20, 6, 4)
    assert not diagonal.is_contiguous()

    solution = solve_tridiagonal(lower, diagonal, upper, shared)
    reference = solve_tridiagonal(
        lower.contiguous(), diagonal.contiguous(), upper.contiguous(), shared.clone()
    )

    assert torch.equal(solution, reference)


def test_repeated_solves_and_gradients_are_bitwise_equal(
    device: torch.device, dtype: torch.dtype
) -> None:
    system = [
        tensor.requires_grad_()
        for tensor in tridiagonal_system(70, size=129, device=device, dtype=dtype)
    ]

    def run() -> tuple[torch.Tensor, ...]:
        solution = solve_tridiagonal(*system)
        return (solution, *torch.autograd.grad(solution.square().sum(), system))

    first, second = run(), run()

    for one, other in zip(first, second, strict=True):
        assert torch.equal(one, other)


# The solve is batched over leading dimensions, and its `vmap` rule moves the
# mapped dimension there.


@pytest.mark.parametrize(
    "in_dims",
    [
        (0, 0, 0, 0),
        (1, 1, 1, 1),
        (-2, 0, 1, -2),
        (None, 0, None, None),
        (0, None, None, 0),
        (None, None, 1, None),
    ],
)
def test_vmap_over_any_dimension_of_any_subset_of_inputs(
    in_dims: tuple[int | None, ...],
) -> None:
    system = tridiagonal_system(3, 4, size=6)
    # Mapped inputs keep one batch dimension of size 4 besides the mapped
    # one of size 3. Unmapped inputs keep the batch dimension of size 4.
    inputs = [
        tensor[0] if dim is None else tensor.movedim(0, dim)
        for tensor, dim in zip(system, in_dims, strict=True)
    ]

    mapped = torch.func.vmap(solve_tridiagonal, in_dims=in_dims)(*inputs)

    looped = torch.stack(
        [
            solve_tridiagonal(
                *(
                    tensor if dim is None else tensor.select(dim, index)
                    for tensor, dim in zip(inputs, in_dims, strict=True)
                )
            )
            for index in range(3)
        ]
    )
    torch.testing.assert_close(mapped, looped)


def test_vmap_aligns_inputs_with_different_numbers_of_batch_dimensions() -> None:
    lower, diagonal, upper, _ = tridiagonal_system(7, size=6)
    rhs = torch.randn(5, 6, dtype=torch.float64)

    # Each example has a matrix without batch dimension and 5 right-hand
    # sides, so the mapped dimension of size 7 must not meet the 5.
    mapped = torch.func.vmap(solve_tridiagonal, in_dims=(0, 0, 0, None))(
        lower, diagonal, upper, rhs
    )

    assert mapped.shape == (7, 5, 6)
    reference = solve_dense(
        lower[:, None], diagonal[:, None], upper[:, None], rhs.expand(7, 5, 6)
    )
    torch.testing.assert_close(mapped, reference)


def test_nested_vmap_equals_the_batched_solve() -> None:
    system = tridiagonal_system(3, 4, size=8)

    mapped = torch.func.vmap(torch.func.vmap(solve_tridiagonal))(*system)

    torch.testing.assert_close(mapped, solve_tridiagonal(*system))


def test_vmap_of_a_jacobian_equals_the_looped_jacobians() -> None:
    lower, diagonal, upper, rhs = tridiagonal_system(4, size=5)

    def solve(diagonal: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        return solve_tridiagonal(lower[0], diagonal, upper[0], rhs)

    for jacobian in (torch.func.jacrev(solve), torch.func.jacfwd(solve)):
        mapped = torch.func.vmap(jacobian)(diagonal, rhs)
        looped = torch.stack(
            [jacobian(diagonal[index], rhs[index]) for index in range(4)]
        )
        torch.testing.assert_close(mapped, looped)


# Forward-mode differentiation: the tangent of the solution solves the same
# system with the right-hand side `rhs_tangent - matrix_tangent @ solution`.


def _jvp(
    function: Callable[..., torch.Tensor],
    primals: tuple[torch.Tensor, ...],
    tangents: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the value and the directional derivative of `function`."""
    value, derivative = torch.func.jvp(function, primals, tangents)[:2]
    return value, derivative


@pytest.mark.parametrize("size", [1, 2, 5, 8, 33])
def test_jvp_matches_central_differences(size: int) -> None:
    system = tridiagonal_system(2, size=size)
    generator = torch.Generator().manual_seed(size)
    tangents = tuple(
        torch.randn(tensor.shape, generator=generator, dtype=torch.float64)
        for tensor in system
    )
    step = 1e-6

    primal, tangent = _jvp(solve_tridiagonal, system, tangents)

    pairs = list(zip(system, tangents, strict=True))
    ahead = solve_tridiagonal(*(x + step * v for x, v in pairs))
    behind = solve_tridiagonal(*(x - step * v for x, v in pairs))
    torch.testing.assert_close(primal, solve_tridiagonal(*system))
    torch.testing.assert_close(
        tangent, (ahead - behind) / (2.0 * step), rtol=1e-7, atol=1e-8
    )


@pytest.mark.parametrize("size", [1, 2, 5, 8])
def test_forward_mode_passes_the_first_and_second_order_checks(size: int) -> None:
    system = [tensor.requires_grad_() for tensor in tridiagonal_system(2, size=size)]

    assert gradcheck(solve_tridiagonal, system, check_forward_ad=True)
    assert gradgradcheck(solve_tridiagonal, system, check_fwd_over_rev=True)


def test_forward_mode_jacobian_equals_reverse_mode(device: torch.device) -> None:
    system = tridiagonal_system(3, size=9, device=device)
    arguments = (0, 1, 2, 3)

    forward = torch.func.jacfwd(solve_tridiagonal, argnums=arguments)(*system)
    reverse = torch.func.jacrev(solve_tridiagonal, argnums=arguments)(*system)

    for one, other in zip(forward, reverse, strict=True):
        torch.testing.assert_close(one, other, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_jvp_with_respect_to_one_input_matches_the_dense_solve(index: int) -> None:
    system = tridiagonal_system(3, size=7)
    direction = torch.randn(3, 7, dtype=torch.float64)

    def partial(tensor: torch.Tensor) -> torch.Tensor:
        inputs = [*system[:index], tensor, *system[index + 1 :]]
        return solve_tridiagonal(*inputs)

    def dense(tensor: torch.Tensor) -> torch.Tensor:
        inputs = [*system[:index], tensor, *system[index + 1 :]]
        return solve_dense(*inputs)

    _, tangent = _jvp(partial, (system[index],), (direction,))
    _, reference = _jvp(dense, (system[index],), (direction,))

    torch.testing.assert_close(tangent, reference, rtol=1e-10, atol=1e-12)


def test_jvp_has_the_shape_of_the_solution_when_inputs_broadcast() -> None:
    lower, diagonal, upper, _ = tridiagonal_system(size=6)
    rhs = torch.randn(4, 6, dtype=torch.float64)
    direction = torch.randn(6, dtype=torch.float64)

    # Only the shared matrix has a tangent, and the solution is batched.
    _, tangent = _jvp(
        lambda diagonal: solve_tridiagonal(lower, diagonal, upper, rhs),
        (diagonal,),
        (direction,),
    )

    assert tangent.shape == (4, 6)
    solution = solve_tridiagonal(lower, diagonal, upper, rhs)
    reference = solve_dense(lower, diagonal, upper, -direction * solution)
    torch.testing.assert_close(tangent, reference, rtol=1e-10, atol=1e-12)


def test_tangents_of_the_ignored_entries_have_no_effect() -> None:
    lower, diagonal, upper, rhs = tridiagonal_system(2, size=6)
    lower_direction = torch.zeros_like(lower)
    upper_direction = torch.zeros_like(upper)
    lower_direction[..., 0] = 1.0
    upper_direction[..., -1] = 1.0

    _, tangent = _jvp(
        lambda lower, upper: solve_tridiagonal(lower, diagonal, upper, rhs),
        (lower, upper),
        (lower_direction, upper_direction),
    )

    assert torch.equal(tangent, torch.zeros_like(tangent))


def test_half_precision_jvp_keeps_the_input_dtype(half_dtype: torch.dtype) -> None:
    system = tuple(tensor.to(half_dtype) for tensor in tridiagonal_system(2, size=8))

    primal, tangent = _jvp(solve_tridiagonal, system, system)

    assert primal.dtype == half_dtype
    assert tangent.dtype == half_dtype
    assert bool(torch.isfinite(tangent).all())


def test_jvp_without_any_tangent_returns_none() -> None:
    lower, diagonal, upper, rhs = tridiagonal_system(2, size=6)
    solution = solve_tridiagonal(lower, diagonal, upper, rhs)
    context = SimpleNamespace(saved_tensors=(lower, diagonal, upper, solution))

    assert _TridiagonalSolve.jvp(context, None, None, None, None) is None
    only_rhs = _TridiagonalSolve.jvp(context, None, None, None, rhs)
    assert only_rhs is not None
    torch.testing.assert_close(only_rhs, solution)


def test_jvp_never_synchronises(host_sync_counter: HostSyncCounter) -> None:
    system = tridiagonal_system(3, size=65)

    with host_sync_counter() as syncs:
        torch.func.jvp(solve_tridiagonal, system, system)

    assert syncs == []


# Operation budgets. A GPU solve of a few hundred systems is bound by the
# number of kernels it launches, and that number depends on shapes only.


@pytest.mark.parametrize(("small", "large"), [(9, 17), (17, 33), (33, 65)])
def test_a_reduction_level_costs_eight_operations(
    small: int, large: int, operation_counter: OperationCounter
) -> None:
    counts = []
    for size in (small, large):
        system = tridiagonal_system(3, size=size)
        with operation_counter() as operations:
            _solve(*system, levels=(size - 1).bit_length())
        counts.append(len(operations))

    # Both solves reduce fully, and the larger one needs one level more.
    assert counts[1] - counts[0] == 8


@pytest.mark.parametrize("levels", [0, 2])
def test_a_thomas_row_costs_four_operations(
    levels: int, operation_counter: OperationCounter
) -> None:
    counts = []
    for rows in (10, 30):
        system = tridiagonal_system(3, size=rows << levels)
        with operation_counter() as operations:
            _solve(*system, levels=levels)
        counts.append(len(operations))

    assert counts[1] - counts[0] == 4 * 20


@pytest.mark.parametrize(
    ("size", "levels"), [(1, 0), (64, 0), (401, 0), (401, 3), (401, 7), (401, 9)]
)
def test_operation_count_stays_within_its_budget(
    size: int, levels: int, operation_counter: OperationCounter
) -> None:
    system = tridiagonal_system(5, size=size)
    rows = 0 if levels == (size - 1).bit_length() else -(-size // (1 << levels))

    with operation_counter() as operations:
        _solve(*system, levels=levels)

    # Twelve operations set the buffers up and copy the solution out.
    assert len(operations) <= 12 + 8 * levels + 4 * rows


def test_backward_and_jvp_add_one_solve_and_a_few_operations(
    operation_counter: OperationCounter,
) -> None:
    system = [tensor.requires_grad_() for tensor in tridiagonal_system(5, size=65)]
    detached = tuple(tensor.detach() for tensor in system)
    with operation_counter() as forward:
        solve_tridiagonal(*detached)

    with operation_counter() as reverse:
        torch.autograd.grad(solve_tridiagonal(*system).sum(), system)
    with operation_counter() as tangent:
        torch.func.jvp(solve_tridiagonal, detached, detached)

    assert len(reverse) <= 2 * len(forward) + 16
    assert len(tangent) <= 2 * len(forward) + 16


@pytest.mark.gpu
@pytest.mark.parametrize("levels", [0, 3, 9])
def test_gpu_memory_stays_within_two_reduction_buffers(levels: int) -> None:
    systems, size = 64, 401
    system = tridiagonal_system(systems, size=size, device="cuda")
    extent = size + (1 << levels) + (1 << levels >> 1)
    buffers = 2 if levels else 1
    budget = 8 * systems * (3 * extent * buffers + size)
    _solve(*system, levels=levels)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()

    _solve(*system, levels=levels)

    peak = torch.cuda.max_memory_allocated() - before
    assert peak <= 1.05 * budget + 4096


# The adjoint solve, A^T x = d, given the diagonals of A.


def solve_dense_adjoint(
    lower: torch.Tensor, diagonal: torch.Tensor, upper: torch.Tensor, rhs: torch.Tensor
) -> torch.Tensor:
    """Solve with the transpose of the dense matrix, by `torch.linalg.solve`."""
    matrix = dense_tridiagonal(lower, diagonal, upper).mT
    batch = torch.broadcast_shapes(matrix.shape[:-2], rhs.shape[:-1])
    solution: torch.Tensor = torch.linalg.solve(
        matrix.expand(*batch, *matrix.shape[-2:]),
        rhs.expand(*batch, rhs.shape[-1]).unsqueeze(-1),
    )
    return solution.squeeze(-1)


@pytest.mark.parametrize("size", [1, 2, 3, 8, 17, 401])
def test_adjoint_solve_matches_the_dense_transposed_solve(
    size: int, device: torch.device, dtype: torch.dtype
) -> None:
    system = tridiagonal_system(3, size=size, device=device, dtype=dtype)

    solution = solve_tridiagonal(*system, adjoint=True)

    tolerance = rounding_tolerance(dtype)
    torch.testing.assert_close(
        solution, solve_dense_adjoint(*system), rtol=tolerance, atol=tolerance
    )


def test_adjoint_solve_differs_from_the_plain_solve() -> None:
    system = tridiagonal_system(2, size=9)

    assert not torch.allclose(
        solve_tridiagonal(*system, adjoint=True), solve_tridiagonal(*system)
    )


def test_adjoint_solve_ignores_the_entries_outside_the_matrix() -> None:
    lower, diagonal, upper, rhs = tridiagonal_system(2, size=7)
    changed_lower, changed_upper = lower.clone(), upper.clone()
    changed_lower[..., 0] = 5.0
    changed_upper[..., -1] = -3.0

    solution = solve_tridiagonal(lower, diagonal, upper, rhs, adjoint=True)

    assert torch.equal(
        solution,
        solve_tridiagonal(changed_lower, diagonal, changed_upper, rhs, adjoint=True),
    )


def test_adjoint_solve_broadcasts_one_matrix_over_many_right_hand_sides() -> None:
    lower, diagonal, upper, _ = tridiagonal_system(size=33)
    rhs = torch.randn(6, 33, dtype=torch.float64)

    solution = solve_tridiagonal(lower, diagonal, upper, rhs, adjoint=True)

    assert solution.shape == (6, 33)
    tolerance = rounding_tolerance(torch.float64)
    torch.testing.assert_close(
        solution,
        solve_dense_adjoint(lower, diagonal, upper, rhs),
        rtol=tolerance,
        atol=tolerance,
    )


@pytest.mark.parametrize("size", [1, 2, 5, 8])
def test_adjoint_solve_passes_the_gradient_checks(size: int) -> None:
    system = tuple(
        tensor.requires_grad_() for tensor in tridiagonal_system(2, size=size)
    )

    def adjoint(*tensors: torch.Tensor) -> torch.Tensor:
        return solve_tridiagonal(*tensors, adjoint=True)

    assert gradcheck(adjoint, system, check_forward_ad=True)
    assert gradgradcheck(adjoint, system)


def test_adjoint_solve_under_vmap_equals_the_batched_solve() -> None:
    lower, diagonal, upper, _ = tridiagonal_system(size=17)
    rhs = torch.randn(5, 17, dtype=torch.float64)

    mapped = torch.func.vmap(
        lambda right: solve_tridiagonal(lower, diagonal, upper, right, adjoint=True)
    )(rhs)

    assert torch.equal(
        mapped, solve_tridiagonal(lower, diagonal, upper, rhs, adjoint=True)
    )


def test_adjoint_solve_never_synchronises_and_adds_two_operations(
    host_sync_counter: HostSyncCounter, operation_counter: OperationCounter
) -> None:
    system = tridiagonal_system(5, size=65)
    with operation_counter() as plain:
        solve_tridiagonal(*system)

    with host_sync_counter() as syncs, operation_counter() as adjoint:
        solve_tridiagonal(*system, adjoint=True)

    assert syncs == []
    # Two paddings move the off-diagonals into place.
    assert len(adjoint) == len(plain) + 2


# Solves captured in a CUDA graph, whose replays launch kernels almost for
# free, aim at fewer systems per multiprocessor.


@pytest.fixture
def twenty_multiprocessors() -> Iterator[None]:
    """Make every CUDA device report 20 streaming multiprocessors."""
    properties = SimpleNamespace(multi_processor_count=20)
    _target_systems.cache_clear()
    with patch.object(torch.cuda, "get_device_properties", return_value=properties):
        yield
    _target_systems.cache_clear()


@pytest.mark.usefixtures("twenty_multiprocessors")
def test_captured_solves_aim_at_fewer_systems_per_multiprocessor() -> None:
    assert _target_systems("cuda", 0) == 1024 * 20
    assert _target_systems("cuda", 0, captured=True) == 128 * 20


@pytest.mark.usefixtures("twenty_multiprocessors")
@pytest.mark.parametrize(("capturing", "levels"), [(False, 7), (True, 4)])
def test_the_rule_asks_the_stream_whether_it_is_captured(
    capturing: bool, levels: int
) -> None:
    with patch.object(
        torch.cuda, "is_current_stream_capturing", return_value=capturing
    ):
        assert _reduction_levels(401, 192, torch.device("cuda")) == levels


def test_a_cpu_solve_never_asks_about_capture() -> None:
    with patch.object(
        torch.cuda, "is_current_stream_capturing", side_effect=AssertionError
    ):
        solve_tridiagonal(*tridiagonal_system(4, size=9))


def capture(
    call: Callable[[], torch.Tensor],
) -> tuple[torch.cuda.CUDAGraph, list[torch.Tensor]]:
    """Capture `call` in a CUDA graph, after warm-up on a side stream."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    outputs: list[torch.Tensor] = []
    with torch.cuda.graph(graph):
        outputs.append(call())
    return graph, outputs


@pytest.mark.gpu
def test_a_captured_solve_replays_with_the_levels_of_captured_solves() -> None:
    system = tridiagonal_system(64, 3, size=401, device="cuda")
    graph, (solution,) = capture(lambda: solve_tridiagonal(*system))

    graph.replay()
    torch.cuda.synchronize()

    levels = _reduction_levels(401, 192, torch.device("cuda"), captured=True)
    assert torch.equal(solution, _solve(*system, levels=levels))
    tolerance = rounding_tolerance(torch.float64)
    torch.testing.assert_close(
        solution.cpu(),
        solve_dense(*(tensor.cpu() for tensor in system)),
        rtol=tolerance,
        atol=tolerance,
    )


@pytest.mark.gpu
def test_a_replay_solves_the_systems_copied_into_its_inputs() -> None:
    system = tridiagonal_system(8, size=65, device="cuda")
    graph, (solution,) = capture(lambda: solve_tridiagonal(*system))
    fresh = tridiagonal_system(8, size=65, device="cuda", seed=7)

    for tensor, values in zip(system, fresh, strict=True):
        tensor.copy_(values)
    graph.replay()
    torch.cuda.synchronize()

    tolerance = rounding_tolerance(torch.float64)
    torch.testing.assert_close(
        solution.cpu(),
        solve_dense(*(tensor.cpu() for tensor in fresh)),
        rtol=tolerance,
        atol=tolerance,
    )
