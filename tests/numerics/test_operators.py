"""Tests for `meanflux.numerics.operators`."""

import itertools
import math

import pytest
import torch
import torch.nn.functional as F
from hypothesis import given
from hypothesis import strategies as st
from torch.autograd import gradcheck, gradgradcheck

from meanflux import Grid
from meanflux.numerics import (
    one_sided_differences,
    solve_tridiagonal,
    upwind_generator,
)
from tests.fixture_types import HostSyncCounter, OperationCounter
from tests.oracles import dense_tridiagonal, upwind_coefficients, upwind_matrix
from tests.tolerances import rounding_tolerance

SIZES = (1, 2, 3, 8, 65)
SPACING = 0.25


def apply_tridiagonal(
    lower: torch.Tensor,
    diagonal: torch.Tensor,
    upper: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    """Multiply grid functions by a tridiagonal matrix in the layout of D30."""
    padded = F.pad(values, (1, 1))
    return lower * padded[..., :-2] + diagonal * values + upper * padded[..., 2:]


def transposed(
    lower: torch.Tensor, diagonal: torch.Tensor, upper: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the diagonals of the transposed matrix in the same layout."""
    return F.pad(upper, (1, 0))[..., :-1], diagonal, F.pad(lower, (0, 1))[..., 1:]


def observed_order(errors: list[float]) -> list[float]:
    """Return the convergence orders between successive halvings of h."""
    return [math.log2(coarse / fine) for coarse, fine in itertools.pairwise(errors)]


# One-sided differences.


def test_differences_of_a_quadratic_are_exact(
    device: torch.device, dtype: torch.dtype
) -> None:
    grid = Grid(lower=-1.0, upper=2.0, size=13)
    points = grid.points(dtype=dtype, device=device)

    forward, backward = one_sided_differences(points**2, spacing=grid.spacing)

    expected_forward = 2.0 * points + grid.spacing
    expected_backward = 2.0 * points - grid.spacing
    expected_forward[-1] = 0.0
    expected_backward[0] = 0.0
    tolerance = rounding_tolerance(dtype)
    torch.testing.assert_close(forward, expected_forward, rtol=0.0, atol=tolerance)
    torch.testing.assert_close(backward, expected_backward, rtol=0.0, atol=tolerance)


def test_differences_across_the_ends_are_zero() -> None:
    values = torch.randn(4, 3, 17, dtype=torch.float64)

    forward, backward = one_sided_differences(values, spacing=SPACING)

    assert torch.equal(forward[..., -1], torch.zeros(4, 3, dtype=torch.float64))
    assert torch.equal(backward[..., 0], torch.zeros(4, 3, dtype=torch.float64))


def test_backward_difference_is_the_forward_difference_shifted() -> None:
    values = torch.randn(5, 33, dtype=torch.float64)

    forward, backward = one_sided_differences(values, spacing=SPACING)

    assert torch.equal(backward[..., 1:], forward[..., :-1])


def test_differences_of_a_constant_are_zero() -> None:
    values = torch.full((2, 9), 3.7, dtype=torch.float64)

    forward, backward = one_sided_differences(values, spacing=SPACING)

    assert not forward.any()
    assert not backward.any()


def test_single_point_grid_has_zero_differences() -> None:
    forward, backward = one_sided_differences(
        torch.tensor([[1.5], [2.5]], dtype=torch.float64), spacing=SPACING
    )

    assert torch.equal(forward, torch.zeros(2, 1, dtype=torch.float64))
    assert torch.equal(backward, torch.zeros(2, 1, dtype=torch.float64))


def test_differences_converge_at_first_order() -> None:
    errors = []
    for size in (41, 81, 161, 321):
        grid = Grid(lower=0.0, upper=1.0, size=size)
        points = grid.points(dtype=torch.float64)
        forward, backward = one_sided_differences(
            torch.sin(math.pi * points), spacing=grid.spacing
        )
        exact = math.pi * torch.cos(math.pi * points)
        interior = slice(1, -1)
        errors.append(
            max(
                float((forward - exact)[interior].abs().max()),
                float((backward - exact)[interior].abs().max()),
            )
        )

    assert all(0.95 < order < 1.05 for order in observed_order(errors))


@pytest.mark.parametrize("batch", [(), (1,), (4,), (2, 3), (2, 1, 3)])
def test_batched_differences_equal_looped_differences(batch: tuple[int, ...]) -> None:
    values = torch.randn(*batch, 17, dtype=torch.float64)

    forward, backward = one_sided_differences(values, spacing=SPACING)

    flat = values.reshape(-1, 17)
    looped = [one_sided_differences(row, spacing=SPACING) for row in flat]
    assert torch.equal(
        forward, torch.stack([pair[0] for pair in looped]).view_as(values)
    )
    assert torch.equal(
        backward, torch.stack([pair[1] for pair in looped]).view_as(values)
    )


def test_differences_preserve_device_and_dtype(
    device: torch.device, dtype: torch.dtype
) -> None:
    values = torch.randn(3, 2, 11, device=device, dtype=dtype)

    forward, backward = one_sided_differences(values, spacing=SPACING)

    for result in (forward, backward):
        assert result.shape == values.shape
        assert result.device == values.device
        assert result.dtype == dtype


def test_half_precision_differences_are_computed_in_float32(
    half_dtype: torch.dtype,
) -> None:
    values = torch.randn(4, 33).to(half_dtype)

    forward, backward = one_sided_differences(values, spacing=0.1)

    reference = one_sided_differences(values.float(), spacing=0.1)
    assert forward.dtype == backward.dtype == half_dtype
    assert torch.equal(forward, reference[0].to(half_dtype))
    assert torch.equal(backward, reference[1].to(half_dtype))


def test_differences_pass_the_gradient_checks() -> None:
    values = torch.randn(2, 7, dtype=torch.float64, requires_grad=True)

    def differences(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return one_sided_differences(tensor, spacing=SPACING)

    assert gradcheck(differences, (values,), check_forward_ad=True)
    assert gradgradcheck(differences, (values,))


def test_differences_under_vmap_equal_the_batched_differences() -> None:
    values = torch.randn(6, 3, 9, dtype=torch.float64)

    mapped = torch.func.vmap(
        lambda tensor: one_sided_differences(tensor, spacing=SPACING), in_dims=1
    )(values)

    batched = one_sided_differences(values.movedim(1, 0), spacing=SPACING)
    assert torch.equal(mapped[0], batched[0])
    assert torch.equal(mapped[1], batched[1])


def test_differences_never_synchronise(host_sync_counter: HostSyncCounter) -> None:
    values = torch.randn(4, 3, 65, dtype=torch.float64, requires_grad=True)

    with host_sync_counter() as syncs:
        forward, backward = one_sided_differences(values, spacing=SPACING)
        torch.autograd.grad((forward + backward).sum(), values)

    assert syncs == []


def test_differences_cost_four_operations(operation_counter: OperationCounter) -> None:
    values = torch.randn(64, 3, 401, dtype=torch.float64)

    with operation_counter() as operations:
        one_sided_differences(values, spacing=SPACING)

    assert len(operations) == 4


def test_differences_leave_their_input_unchanged() -> None:
    values = torch.randn(3, 17, dtype=torch.float64)
    copy = values.clone()

    one_sided_differences(values, spacing=SPACING)

    assert torch.equal(values, copy)


def test_differences_reject_integer_tensors() -> None:
    with pytest.raises(TypeError, match="floating-point"):
        one_sided_differences(torch.arange(5), spacing=SPACING)


def test_differences_reject_scalars() -> None:
    with pytest.raises(ValueError, match="scalar"):
        one_sided_differences(torch.tensor(1.0), spacing=SPACING)


def test_differences_reject_an_empty_grid() -> None:
    with pytest.raises(ValueError, match="at least one grid point"):
        one_sided_differences(torch.empty(3, 0), spacing=SPACING)


@pytest.mark.parametrize(
    ("spacing", "error", "match"),
    [
        (0.0, ValueError, "spacing > 0"),
        (-0.5, ValueError, "spacing > 0"),
        (math.nan, ValueError, "finite"),
        (math.inf, ValueError, "finite"),
        (True, TypeError, "Python real number"),
        (torch.tensor(0.5), TypeError, "Python real number"),
    ],
)
def test_differences_reject_an_invalid_spacing(
    spacing: object, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        one_sided_differences(torch.ones(5), spacing=spacing)  # type: ignore[arg-type]


# Upwind generator.


@pytest.mark.parametrize("size", SIZES)
def test_generator_matches_the_looped_reference(
    size: int, device: torch.device, dtype: torch.dtype
) -> None:
    upward, downward, diffusion = upwind_coefficients(size=size, seed=size)
    diffusion = diffusion.expand(size).contiguous()

    lower, diagonal, upper = upwind_generator(
        upward.to(device, dtype),
        downward.to(device, dtype),
        diffusion.to(device, dtype),
        spacing=SPACING,
    )

    reference = upwind_matrix(upward, downward, diffusion, SPACING)
    tolerance = rounding_tolerance(dtype) * float(reference.abs().max())
    torch.testing.assert_close(
        dense_tridiagonal(lower, diagonal, upper),
        reference.to(device, dtype),
        rtol=0.0,
        atol=tolerance,
    )


@given(
    seed=st.integers(0, 2**31 - 1),
    size=st.integers(1, 40),
    spacing=st.floats(0.01, 10.0),
    still=st.booleans(),
)
def test_generator_is_monotone(
    seed: int, size: int, spacing: float, still: bool
) -> None:
    upward, downward, diffusion = upwind_coefficients(3, size=size, seed=seed)
    if still:
        diffusion = torch.zeros_like(diffusion)

    lower, diagonal, upper = upwind_generator(
        upward, downward, diffusion, spacing=spacing
    )

    assert bool((lower >= 0).all())
    assert bool((upper >= 0).all())
    assert bool((diagonal <= 0).all())
    assert not lower[..., 0].any()
    assert not upper[..., -1].any()
    row_sums = lower + diagonal + upper
    scale = float(diagonal.abs().max()) + 1.0
    assert float(row_sums.abs().max()) <= rounding_tolerance(torch.float64) * scale


@given(
    seed=st.integers(0, 2**31 - 1),
    size=st.integers(1, 40),
    spacing=st.floats(0.05, 5.0),
    step=st.floats(1e-3, 1e2),
)
def test_implicit_fokker_planck_step_conserves_mass_and_positivity(
    seed: int, size: int, spacing: float, step: float
) -> None:
    upward, downward, diffusion = upwind_coefficients(3, size=size, seed=seed)
    generator = upwind_generator(upward, downward, diffusion, spacing=spacing)
    lower, diagonal, upper = transposed(*generator)
    density = torch.rand(
        3, size, generator=torch.Generator().manual_seed(seed), dtype=torch.float64
    )

    updated = solve_tridiagonal(
        -step * lower, 1.0 - step * diagonal, -step * upper, density
    )

    assert bool((updated >= 0).all())
    stiffness = 1.0 + step * float(generator[1].abs().max())
    torch.testing.assert_close(
        updated.sum(-1),
        density.sum(-1),
        rtol=rounding_tolerance(torch.float64) * stiffness,
        atol=0.0,
    )


@given(
    seed=st.integers(0, 2**31 - 1),
    size=st.integers(1, 40),
    spacing=st.floats(0.05, 5.0),
    step=st.floats(1e-3, 1e2),
)
def test_implicit_hjb_step_obeys_the_discrete_maximum_principle(
    seed: int, size: int, spacing: float, step: float
) -> None:
    lower, diagonal, upper = upwind_generator(
        *upwind_coefficients(3, size=size, seed=seed), spacing=spacing
    )
    values = torch.randn(
        3, size, generator=torch.Generator().manual_seed(seed), dtype=torch.float64
    )

    updated = solve_tridiagonal(
        -step * lower, 1.0 - step * diagonal, -step * upper, values
    )

    stiffness = 1.0 + step * float(diagonal.abs().max())
    margin = rounding_tolerance(torch.float64) * stiffness * float(values.abs().max())
    assert bool((updated <= values.amax(-1, keepdim=True) + margin).all())
    assert bool((updated >= values.amin(-1, keepdim=True) - margin).all())


@pytest.mark.parametrize("step", [1e-3, 1.0, 1e3])
def test_implicit_step_matrix_has_a_nonnegative_inverse(step: float) -> None:
    lower, diagonal, upper = upwind_generator(
        *upwind_coefficients(size=12, seed=7), spacing=SPACING
    )
    matrix = torch.eye(12, dtype=torch.float64) - step * dense_tridiagonal(
        lower, diagonal, upper
    )

    inverse = torch.linalg.inv(matrix)

    assert float(inverse.min()) >= -rounding_tolerance(torch.float64)


def test_generator_reproduces_drift_and_diffusion_on_a_quadratic(
    device: torch.device, dtype: torch.dtype
) -> None:
    grid = Grid(lower=-1.0, upper=1.0, size=21)
    points = grid.points(dtype=dtype, device=device)
    upward, downward, diffusion = upwind_coefficients(
        size=21, device=device, dtype=dtype, seed=3
    )

    applied = apply_tridiagonal(
        *upwind_generator(upward, downward, diffusion, spacing=grid.spacing),
        points**2,
    )

    # The upwind scheme is exact up to its numerical diffusion h |b| / 2.
    expected = (
        2.0 * points * (upward - downward)
        + grid.spacing * (upward + downward)
        + 2.0 * diffusion
    )
    torch.testing.assert_close(
        applied[1:-1],
        expected[1:-1],
        rtol=0.0,
        atol=rounding_tolerance(dtype) * float(expected.abs().max()),
    )


def test_generator_agrees_with_the_one_sided_differences(
    device: torch.device, dtype: torch.dtype
) -> None:
    upward, downward, diffusion = upwind_coefficients(
        4, 2, size=33, device=device, dtype=dtype, seed=5
    )
    values = torch.randn(4, 2, 33, device=device, dtype=dtype)

    applied = apply_tridiagonal(
        *upwind_generator(upward, downward, diffusion, spacing=SPACING), values
    )

    # This is the linearisation of the HJB residual that a Newton step uses,
    # so it must hold in every row, the two reflecting ends included.
    forward, backward = one_sided_differences(values, spacing=SPACING)
    expected = (
        upward * forward
        - downward * backward
        + diffusion * (forward - backward) / SPACING
    )
    scale = float(expected.abs().max())
    torch.testing.assert_close(
        applied, expected, rtol=0.0, atol=rounding_tolerance(dtype) * scale
    )


@pytest.mark.parametrize(("with_drift", "order"), [(True, 1.0), (False, 2.0)])
def test_generator_converges_at_the_order_of_the_scheme(
    with_drift: bool, order: float
) -> None:
    errors = []
    for size in (41, 81, 161, 321):
        grid = Grid(lower=0.0, upper=1.0, size=size)
        points = grid.points(dtype=torch.float64)
        drift = (torch.sin(2.0 * math.pi * points) + 0.3) * with_drift
        diffusion = 0.2 + 0.1 * points
        values = torch.cos(math.pi * points)
        applied = apply_tridiagonal(
            *upwind_generator(
                torch.where(drift > 0, drift, 0.0),
                torch.where(drift < 0, -drift, 0.0),
                diffusion,
                spacing=grid.spacing,
            ),
            values,
        )
        exact = -math.pi * drift * torch.sin(math.pi * points) - (
            math.pi**2 * diffusion * values
        )
        errors.append(float((applied - exact)[1:-1].abs().max()))

    assert all(abs(observed - order) < 0.1 for observed in observed_order(errors))


def test_generator_broadcasts_a_diffusion_per_node() -> None:
    upward, downward, _ = upwind_coefficients(5, 3, size=17, seed=2)
    diffusion = torch.tensor([[0.2], [0.5], [0.9]], dtype=torch.float64)

    lower, diagonal, upper = upwind_generator(
        upward, downward, diffusion, spacing=SPACING
    )

    assert lower.shape == diagonal.shape == upper.shape == (5, 3, 17)
    matrices = dense_tridiagonal(lower, diagonal, upper)
    for scenario in range(5):
        for node in range(3):
            reference = upwind_matrix(
                upward[scenario, node],
                downward[scenario, node],
                diffusion[node].expand(17),
                SPACING,
            )
            torch.testing.assert_close(
                matrices[scenario, node], reference, rtol=1e-14, atol=1e-12
            )


@pytest.mark.parametrize("batch", [(), (1,), (4,), (2, 3), (2, 1, 3)])
def test_batched_generator_equals_looped_generators(batch: tuple[int, ...]) -> None:
    upward, downward, diffusion = upwind_coefficients(*batch, size=17, seed=1)

    result = upwind_generator(upward, downward, diffusion, spacing=SPACING)

    looped = [
        upwind_generator(up, down, nu, spacing=SPACING)
        for up, down, nu in zip(
            upward.reshape(-1, 17),
            downward.reshape(-1, 17),
            diffusion.reshape(-1, 1),
            strict=True,
        )
    ]
    for index, diagonal in enumerate(result):
        stacked = torch.stack([triple[index] for triple in looped])
        assert torch.equal(diagonal, stacked.view_as(diagonal))


def test_drifts_broadcast_against_each_other() -> None:
    upward = torch.rand(9, dtype=torch.float64)
    downward = torch.rand(4, 9, dtype=torch.float64)
    diffusion = torch.tensor([0.5], dtype=torch.float64)

    result = upwind_generator(upward, downward, diffusion, spacing=SPACING)

    reference = upwind_generator(
        upward.expand(4, 9), downward, diffusion.expand(4, 1), spacing=SPACING
    )
    for diagonal, expected in zip(result, reference, strict=True):
        assert diagonal.shape == (4, 9)
        assert torch.equal(diagonal, expected)


def test_generator_preserves_device_and_dtype(
    device: torch.device, dtype: torch.dtype
) -> None:
    coefficients = upwind_coefficients(3, size=11, device=device, dtype=dtype)

    for diagonal in upwind_generator(*coefficients, spacing=SPACING):
        assert diagonal.shape == (3, 11)
        assert diagonal.device.type == device.type
        assert diagonal.dtype == dtype


def test_half_precision_generator_is_computed_in_float32(
    half_dtype: torch.dtype,
) -> None:
    coefficients = upwind_coefficients(4, size=33, dtype=half_dtype)

    result = upwind_generator(*coefficients, spacing=0.1)

    reference = upwind_generator(
        *(tensor.float() for tensor in coefficients), spacing=0.1
    )
    for diagonal, expected in zip(result, reference, strict=True):
        assert diagonal.dtype == half_dtype
        assert torch.equal(diagonal, expected.to(half_dtype))


def test_generator_passes_the_gradient_checks() -> None:
    upward, downward, diffusion = (
        tensor.requires_grad_() for tensor in upwind_coefficients(2, size=6)
    )

    def generator(
        *inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return upwind_generator(*inputs, spacing=SPACING)

    inputs = (upward, downward, diffusion)
    assert gradcheck(generator, inputs, check_forward_ad=True)
    assert gradgradcheck(generator, inputs)


def test_drift_leaving_the_grid_has_no_effect() -> None:
    upward, downward, diffusion = (
        tensor.requires_grad_() for tensor in upwind_coefficients(size=6)
    )

    lower, diagonal, upper = upwind_generator(
        upward, downward, diffusion, spacing=SPACING
    )
    grads = torch.autograd.grad(
        (lower + 2.0 * diagonal + 3.0 * upper).sum(), (upward, downward)
    )

    assert grads[0][-1] == 0.0
    assert grads[1][0] == 0.0


def test_generator_under_vmap_equals_the_batched_generator() -> None:
    upward, downward, diffusion = upwind_coefficients(6, 3, size=9)

    mapped = torch.func.vmap(
        lambda up, down, nu: upwind_generator(up, down, nu, spacing=SPACING),
        in_dims=(1, 1, 1),
    )(upward, downward, diffusion)

    batched = upwind_generator(
        upward.movedim(1, 0),
        downward.movedim(1, 0),
        diffusion.movedim(1, 0),
        spacing=SPACING,
    )
    for diagonal, expected in zip(mapped, batched, strict=True):
        assert torch.equal(diagonal, expected)


def test_generator_never_synchronises(host_sync_counter: HostSyncCounter) -> None:
    coefficients = [
        tensor.requires_grad_() for tensor in upwind_coefficients(4, 3, size=65)
    ]

    with host_sync_counter() as syncs:
        result = upwind_generator(*coefficients, spacing=SPACING)
        torch.autograd.grad(torch.stack(result).sum(), coefficients)

    assert syncs == []


def test_validation_synchronises_once_per_input(
    host_sync_counter: HostSyncCounter,
) -> None:
    coefficients = upwind_coefficients(4, 3, size=65)

    with host_sync_counter() as syncs:
        upwind_generator(*coefficients, spacing=SPACING, validate=True)

    assert syncs == ["__bool__"] * 3


def test_generator_costs_seven_operations(operation_counter: OperationCounter) -> None:
    coefficients = upwind_coefficients(64, 3, size=401)

    with operation_counter() as operations:
        upwind_generator(*coefficients, spacing=SPACING)

    assert len(operations) == 7


def test_generator_leaves_its_inputs_unchanged_and_owns_its_outputs() -> None:
    upward = torch.zeros(3, 9, dtype=torch.float64)
    downward = torch.zeros(3, 9, dtype=torch.float64)
    diffusion = torch.full((3, 9), 0.5, dtype=torch.float64)
    copies = [tensor.clone() for tensor in (upward, downward, diffusion)]

    result = upwind_generator(upward, downward, diffusion, spacing=SPACING)

    for tensor, copy in zip((upward, downward, diffusion), copies, strict=True):
        assert torch.equal(tensor, copy)
    inputs = {tensor.untyped_storage().data_ptr() for tensor in copies}
    pointers = {diagonal.untyped_storage().data_ptr() for diagonal in result}
    assert not pointers & inputs
    assert len(pointers) == 3


def test_generator_rejects_integer_tensors() -> None:
    ones = torch.ones(5, dtype=torch.int64)

    with pytest.raises(TypeError, match="floating-point"):
        upwind_generator(ones, ones, ones, spacing=SPACING)


def test_generator_rejects_mixed_dtypes() -> None:
    upward, downward, diffusion = upwind_coefficients(size=5)

    with pytest.raises(TypeError, match="one dtype"):
        upwind_generator(upward, downward.float(), diffusion, spacing=SPACING)


def test_generator_rejects_mixed_devices() -> None:
    upward, downward, diffusion = upwind_coefficients(size=5)

    with pytest.raises(ValueError, match="one device"):
        upwind_generator(upward, downward, diffusion.to("meta"), spacing=SPACING)


def test_generator_rejects_scalars() -> None:
    scalar = torch.tensor(1.0)

    with pytest.raises(ValueError, match="scalar"):
        upwind_generator(scalar, scalar, scalar, spacing=SPACING)


def test_generator_rejects_drifts_of_different_grid_sizes() -> None:
    upward, downward, diffusion = upwind_coefficients(size=5)

    with pytest.raises(ValueError, match="one grid size"):
        upwind_generator(upward, downward[:4], diffusion, spacing=SPACING)


def test_generator_rejects_an_empty_grid() -> None:
    empty = torch.empty(2, 0)

    with pytest.raises(ValueError, match="at least one grid point"):
        upwind_generator(empty, empty, torch.ones(2, 1), spacing=SPACING)


def test_generator_rejects_a_diffusion_of_another_grid_size() -> None:
    upward, downward, _ = upwind_coefficients(size=5)

    with pytest.raises(ValueError, match="last dimension 1 or 5"):
        upwind_generator(upward, downward, torch.ones(3).double(), spacing=SPACING)


def test_generator_rejects_batch_shapes_that_do_not_broadcast() -> None:
    upward, downward, _ = upwind_coefficients(2, size=5)
    diffusion = torch.ones(3, 1, dtype=torch.float64)

    with pytest.raises(ValueError, match="broadcast"):
        upwind_generator(upward, downward, diffusion, spacing=SPACING)


def test_generator_rejects_an_invalid_spacing() -> None:
    with pytest.raises(ValueError, match="spacing > 0"):
        upwind_generator(*upwind_coefficients(size=5), spacing=0.0)


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("value", [-1e-3, math.nan, math.inf])
def test_validation_rejects_negative_and_non_finite_inputs(
    index: int, value: float
) -> None:
    coefficients = list(upwind_coefficients(2, size=5))
    coefficients[index] = coefficients[index].clone()
    coefficients[index][..., -1] = value
    name = ("upward_drift", "downward_drift", "diffusion")[index]

    with pytest.raises(ValueError, match=f"Expected {name} to be finite"):
        upwind_generator(*coefficients, spacing=SPACING, validate=True)

    upwind_generator(*coefficients, spacing=SPACING)
