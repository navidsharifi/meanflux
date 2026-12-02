"""Tests for `meanflux.numerics.quadrature`."""

import itertools
import math

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from torch.autograd import gradcheck, gradgradcheck

from meanflux import Grid
from meanflux.numerics import (
    lower_partial_moment,
    midpoint,
    solve_tridiagonal,
    upwind_generator,
)
from tests.fixture_types import HostSyncCounter, OperationCounter
from tests.oracles import (
    exact_partial_moment,
    gaussian_partial_moment,
    upwind_coefficients,
)
from tests.tolerances import rounding_tolerance
from tools.operations import OperationRecorder

GRID = Grid(lower=-1.0, upper=2.0, size=13)


def random_density(*batch: int, size: int, seed: int = 0) -> torch.Tensor:
    """Return positive cell values of shape `(*batch, size)` in float64."""
    generator = torch.Generator().manual_seed(seed)
    return torch.rand((*batch, size), generator=generator, dtype=torch.float64)


def gaussian_samples(grid: Grid, mean: float, deviation: float) -> torch.Tensor:
    """Return a Gaussian density sampled at the grid points, in float64."""
    points = grid.points(dtype=torch.float64)
    scale = deviation * math.sqrt(2.0 * math.pi)
    return torch.exp(-0.5 * ((points - mean) / deviation) ** 2) / scale


def observed_order(errors: list[float]) -> list[float]:
    """Return the convergence orders between successive halvings of h."""
    return [math.log2(coarse / fine) for coarse, fine in itertools.pairwise(errors)]


# Midpoint rule.


def test_midpoint_of_a_constant_is_the_value_times_the_cell_lengths() -> None:
    values = torch.full((2, 9), 1.5, dtype=torch.float64)

    integral = midpoint(values, spacing=0.25)

    torch.testing.assert_close(integral, torch.full((2,), 1.5 * 9 * 0.25).double())


def test_midpoint_integrates_a_gaussian_to_rounding() -> None:
    grid = Grid(lower=-9.0, upper=9.0, size=181)

    integral = midpoint(gaussian_samples(grid, 0.3, 0.7), spacing=grid.spacing)

    # The integrand decays smoothly at both ends, where the rule converges
    # faster than any power of h.
    assert abs(float(integral) - 1.0) < 1e-13


def test_midpoint_gives_the_mass_that_the_fokker_planck_step_conserves() -> None:
    grid = Grid(lower=-3.0, upper=3.0, size=61)
    upward, downward, diffusion = upwind_coefficients(4, size=61, seed=3)
    lower, diagonal, upper = upwind_generator(
        upward, downward, diffusion, spacing=grid.spacing
    )
    step = 0.5
    transposed_lower = torch.nn.functional.pad(upper, (1, 0))[..., :-1]
    transposed_upper = torch.nn.functional.pad(lower, (0, 1))[..., 1:]
    density = random_density(4, size=61)

    updated = solve_tridiagonal(
        -step * transposed_lower,
        1.0 - step * diagonal,
        -step * transposed_upper,
        density,
    )

    torch.testing.assert_close(
        midpoint(updated, spacing=grid.spacing),
        midpoint(density, spacing=grid.spacing),
        rtol=rounding_tolerance(torch.float64),
        atol=0.0,
    )


def test_midpoint_of_an_empty_grid_is_zero() -> None:
    assert torch.equal(midpoint(torch.empty(3, 0), spacing=0.5), torch.zeros(3))


@pytest.mark.parametrize("batch", [(), (1,), (4,), (2, 3), (2, 1, 3)])
def test_batched_midpoint_equals_looped_midpoints(batch: tuple[int, ...]) -> None:
    values = random_density(*batch, size=17)

    integral = midpoint(values, spacing=0.3)

    looped = [midpoint(row, spacing=0.3) for row in values.reshape(-1, 17)]
    assert torch.equal(integral, torch.stack(looped).view(batch))


def test_midpoint_preserves_device_and_dtype(
    device: torch.device, dtype: torch.dtype
) -> None:
    values = torch.rand(3, 2, 11, device=device, dtype=dtype)

    integral = midpoint(values, spacing=0.1)

    assert integral.shape == (3, 2)
    assert integral.device == values.device
    assert integral.dtype == dtype


def test_half_precision_midpoint_is_computed_in_float32(
    half_dtype: torch.dtype,
) -> None:
    values = torch.rand(4, 401).to(half_dtype)

    integral = midpoint(values, spacing=0.02)

    assert integral.dtype == half_dtype
    assert torch.equal(integral, midpoint(values.float(), spacing=0.02).to(half_dtype))


def test_midpoint_passes_the_gradient_checks() -> None:
    values = random_density(3, size=6).requires_grad_()

    def integral(tensor: torch.Tensor) -> torch.Tensor:
        return midpoint(tensor, spacing=0.25)

    assert gradcheck(integral, (values,), check_forward_ad=True)
    assert gradgradcheck(integral, (values,))


def test_midpoint_under_vmap_equals_the_batched_midpoint() -> None:
    values = random_density(5, 3, size=9)

    mapped = torch.func.vmap(lambda row: midpoint(row, spacing=0.5), in_dims=1)(values)

    assert torch.equal(mapped, midpoint(values.movedim(1, 0), spacing=0.5))


def test_midpoint_never_synchronises_and_costs_two_operations(
    host_sync_counter: HostSyncCounter, operation_counter: OperationCounter
) -> None:
    values = random_density(64, 3, size=401)

    with host_sync_counter() as syncs, operation_counter() as operations:
        midpoint(values, spacing=0.2)

    assert syncs == []
    assert len(operations) == 2


def test_midpoint_rejects_integer_tensors_and_scalars() -> None:
    with pytest.raises(TypeError, match="floating-point"):
        midpoint(torch.arange(4), spacing=0.5)
    with pytest.raises(ValueError, match="scalar"):
        midpoint(torch.tensor(1.0), spacing=0.5)


@pytest.mark.parametrize(
    ("spacing", "error"),
    [(0.0, ValueError), (math.nan, ValueError), (torch.tensor(0.5), TypeError)],
)
def test_midpoint_rejects_an_invalid_spacing(
    spacing: object, error: type[Exception]
) -> None:
    with pytest.raises(error):
        midpoint(torch.ones(4), spacing=spacing)  # type: ignore[arg-type]


# Lower partial moments.

# Thresholds below the first cell, at the outer face of the first cell, at
# a grid point, at a cell face, inside a cell, at the outer face of the last
# cell and above it. The grid has a point at zero and faces at +-0.125.
THRESHOLDS = (-1.7, -1.125, 0.0, 0.125, 0.3, 2.125, 3.1)


@pytest.mark.parametrize("order", [0, 1, 2, 3])
@pytest.mark.parametrize("threshold", THRESHOLDS)
def test_matches_the_exact_oracle(
    order: int, threshold: float, device: torch.device, dtype: torch.dtype
) -> None:
    density = random_density(size=GRID.size, seed=order)
    reference = exact_partial_moment(
        density.tolist(),
        threshold,
        lower=GRID.lower,
        spacing=GRID.spacing,
        order=order,
    )

    moment = lower_partial_moment(
        density.to(device, dtype), threshold, grid=GRID, order=order
    )

    scale = max(abs(reference), 1.0) * 4.0**order
    assert abs(float(moment) - reference) <= rounding_tolerance(dtype) * scale


@given(
    seed=st.integers(0, 2**31 - 1),
    lower=st.floats(-5.0, 5.0),
    length=st.floats(0.1, 10.0),
    size=st.integers(2, 40),
    position=st.floats(-0.2, 1.2),
    order=st.integers(0, 3),
)
def test_matches_the_exact_oracle_on_random_grids(
    seed: int, lower: float, length: float, size: int, position: float, order: int
) -> None:
    grid = Grid(lower=lower, upper=lower + length, size=size)
    threshold = lower + position * length
    density = random_density(size=size, seed=seed)

    moment = lower_partial_moment(density, threshold, grid=grid, order=order)

    reference = exact_partial_moment(
        density.tolist(),
        threshold,
        lower=grid.lower,
        spacing=grid.spacing,
        order=order,
    )
    scale = (1.0 + abs(threshold) + abs(lower) + length) ** (order + 1)
    assert abs(float(moment) - reference) <= rounding_tolerance(torch.float64) * scale


def test_order_zero_runs_from_zero_below_the_grid_to_the_mass_above_it() -> None:
    density = random_density(3, size=GRID.size)
    half = GRID.spacing / 2

    below = lower_partial_moment(density, GRID.lower - half, grid=GRID)
    above = lower_partial_moment(density, GRID.upper + half, grid=GRID)

    assert not below.any()
    # The moment adds the cells with a `matmul` and the rule with a `sum`,
    # so the two agree up to the order of summation, not bit for bit.
    torch.testing.assert_close(
        above,
        midpoint(density, spacing=GRID.spacing),
        rtol=rounding_tolerance(torch.float64),
        atol=0.0,
    )


def test_threshold_need_not_be_a_grid_point() -> None:
    # 0 is a grid point of this grid only up to rounding of `torch.linspace`.
    grid = Grid(lower=-0.7, upper=2.3, size=31)
    density = random_density(size=31)

    at_zero = lower_partial_moment(density, 0.0, grid=grid)
    nearby = lower_partial_moment(density, 1e-12, grid=grid)

    assert abs(float(at_zero - nearby)) <= 1e-12 * float(density.max())
    assert float(at_zero) == pytest.approx(
        exact_partial_moment(
            density.tolist(), 0.0, lower=-0.7, spacing=grid.spacing, order=0
        ),
        abs=1e-14,
    )


@pytest.mark.parametrize("order", [0, 1, 2])
def test_moments_are_continuous_across_cell_faces(order: int) -> None:
    density = random_density(size=GRID.size, seed=4)
    faces = GRID.lower + GRID.spacing * (torch.arange(GRID.size + 1) - 0.5)

    left = lower_partial_moment(density, faces.double() - 1e-12, grid=GRID, order=order)
    right = lower_partial_moment(
        density, faces.double() + 1e-12, grid=GRID, order=order
    )

    # A jump would stay; a slope of at most 13 over 2e-12 does not.
    assert float((left - right).abs().max()) < 1e-10


def gaussian_errors(threshold: float, order: int) -> list[tuple[float, float]]:
    """Return `(h, error)` against the Gaussian closed form on refined grids."""
    pairs = []
    for size in (81, 161, 321, 641):
        grid = Grid(lower=-8.0, upper=8.0, size=size)
        density = gaussian_samples(grid, 0.4, 1.3)
        moment = lower_partial_moment(density, threshold, grid=grid, order=order)
        exact = gaussian_partial_moment(threshold, mean=0.4, deviation=1.3, order=order)
        pairs.append((grid.spacing, abs(float(moment) - exact)))
    return pairs


@pytest.mark.parametrize("order", [0, 1])
def test_converges_to_the_gaussian_closed_form_at_second_order(order: int) -> None:
    # Zero is the centre of a cell on every grid, so the error has the same
    # leading term at every refinement.
    errors = [error for _, error in gaussian_errors(0.0, order)]

    assert all(abs(observed - 2.0) < 0.05 for observed in observed_order(errors))


@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("threshold", [-1.1, 0.37, 1.93])
def test_error_is_bounded_by_h_squared_at_any_threshold(
    order: int, threshold: float
) -> None:
    # Where the threshold falls inside its cell changes with the grid, so the
    # error of order 0 is of order h^2 without a fixed ratio between grids.
    for spacing, error in gaussian_errors(threshold, order):
        assert error <= 0.05 * spacing**2


def test_derivative_in_the_threshold_is_the_density_of_its_cell() -> None:
    density = random_density(size=GRID.size, seed=6)
    inside = torch.tensor([0.3, -0.9, 1.6], dtype=torch.float64, requires_grad=True)
    face = torch.tensor(0.125, dtype=torch.float64, requires_grad=True)

    (inner,) = torch.autograd.grad(
        lower_partial_moment(density, inside, grid=GRID).sum(), inside
    )
    (at_face,) = torch.autograd.grad(
        lower_partial_moment(density, face, grid=GRID), face
    )

    cells = [round((value - GRID.lower) / GRID.spacing) for value in (0.3, -0.9, 1.6)]
    assert torch.equal(inner, density[cells])
    # At a face the derivative takes the cell on the left, here the cell of 0.
    assert torch.equal(at_face, density[4])


def test_derivative_of_order_one_in_the_threshold_is_order_zero() -> None:
    density = random_density(2, size=GRID.size, seed=7)
    threshold = torch.tensor([0.31, 1.02], dtype=torch.float64, requires_grad=True)

    (derivative,) = torch.autograd.grad(
        lower_partial_moment(density, threshold, grid=GRID, order=1).sum(), threshold
    )

    expected = lower_partial_moment(density, threshold.detach(), grid=GRID)
    torch.testing.assert_close(derivative, expected, rtol=1e-14, atol=1e-15)


def test_derivative_in_the_density_is_the_part_of_each_cell_below() -> None:
    density = random_density(size=GRID.size).requires_grad_()

    (weights,) = torch.autograd.grad(
        lower_partial_moment(density, 0.3, grid=GRID), density
    )

    # Cells 0 to 4 lie below 0.125, cell 5 is [0.125, 0.375] and holds 0.175.
    expected = torch.zeros(GRID.size, dtype=torch.float64)
    expected[:5] = GRID.spacing
    expected[5] = 0.3 - 0.125
    torch.testing.assert_close(weights, expected, rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("order", [0, 1, 2])
def test_python_and_tensor_thresholds_agree(order: int) -> None:
    density = random_density(4, size=GRID.size)

    from_number = lower_partial_moment(density, 0.3, grid=GRID, order=order)
    from_tensor = lower_partial_moment(
        density, torch.tensor(0.3, dtype=torch.float64), grid=GRID, order=order
    )

    assert torch.equal(from_number, from_tensor)


def test_a_threshold_per_node_broadcasts_over_scenarios_and_times() -> None:
    density = random_density(5, 3, 7, size=GRID.size)
    threshold = torch.tensor([[-0.2], [0.0], [0.45]], dtype=torch.float64)

    moment = lower_partial_moment(density, threshold, grid=GRID, order=1)

    assert moment.shape == (5, 3, 7)
    for node, value in enumerate((-0.2, 0.0, 0.45)):
        expected = lower_partial_moment(density[:, node], value, grid=GRID, order=1)
        torch.testing.assert_close(moment[:, node], expected, rtol=1e-15, atol=1e-15)


@pytest.mark.parametrize("batch", [(), (1,), (4,), (2, 3), (2, 1, 3)])
def test_batched_moments_equal_looped_moments(batch: tuple[int, ...]) -> None:
    density = random_density(*batch, size=GRID.size)

    moment = lower_partial_moment(density, 0.3, grid=GRID, order=1)

    looped = [
        lower_partial_moment(row, 0.3, grid=GRID, order=1)
        for row in density.reshape(-1, GRID.size)
    ]
    torch.testing.assert_close(
        moment, torch.stack(looped).view(batch), rtol=1e-15, atol=1e-15
    )


def test_moments_preserve_device_and_dtype(
    device: torch.device, dtype: torch.dtype
) -> None:
    density = torch.rand(3, 2, GRID.size, device=device, dtype=dtype)
    threshold = torch.zeros(2, device=device, dtype=dtype)

    for value in (0.0, threshold):
        moment = lower_partial_moment(density, value, grid=GRID, order=1)
        assert moment.shape == (3, 2)
        assert moment.device == density.device
        assert moment.dtype == dtype


def test_half_precision_moments_are_computed_in_float32(
    half_dtype: torch.dtype,
) -> None:
    density = torch.rand(4, GRID.size).to(half_dtype)

    moment = lower_partial_moment(density, 0.3, grid=GRID, order=1)

    reference = lower_partial_moment(density.float(), 0.3, grid=GRID, order=1)
    assert moment.dtype == half_dtype
    assert torch.equal(moment, reference.to(half_dtype))


@pytest.mark.parametrize("order", [0, 1, 2])
def test_moments_pass_the_gradient_checks(order: int) -> None:
    density = random_density(2, size=GRID.size).requires_grad_()
    # Thresholds inside cells, away from the faces where order 0 has kinks.
    threshold = torch.tensor([0.31, -0.62], dtype=torch.float64, requires_grad=True)

    def moment(tensor: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return lower_partial_moment(tensor, target, grid=GRID, order=order)

    assert gradcheck(moment, (density, threshold), check_forward_ad=True)
    assert gradgradcheck(moment, (density, threshold))


def test_moments_under_vmap_equal_the_batched_moments() -> None:
    density = random_density(6, 3, size=GRID.size)
    threshold = torch.tensor([0.1, 0.3, 0.8], dtype=torch.float64)

    mapped = torch.func.vmap(
        lambda tensor, target: lower_partial_moment(tensor, target, grid=GRID, order=1),
        in_dims=(1, 0),
    )(density, threshold)

    batched = lower_partial_moment(density, threshold, grid=GRID, order=1)
    torch.testing.assert_close(mapped, batched.T, rtol=1e-15, atol=1e-15)


def test_moments_never_synchronise(host_sync_counter: HostSyncCounter) -> None:
    density = random_density(4, 3, size=GRID.size).requires_grad_()
    threshold = torch.zeros(3, dtype=torch.float64, requires_grad=True)

    with host_sync_counter() as syncs:
        for value in (0.0, threshold):
            moment = lower_partial_moment(density, value, grid=GRID, order=2)
            torch.autograd.grad(moment.sum(), density)

    assert syncs == []


def test_operation_count_grows_by_two_per_order_above_one(
    operation_counter: OperationCounter,
) -> None:
    density = random_density(64, 3, size=GRID.size)
    counts = []
    for order in range(4):
        with operation_counter() as operations:
            lower_partial_moment(density, 0.0, grid=GRID, order=order)
        counts.append(len(operations))

    assert counts[0] <= 10
    assert counts[1] - counts[0] == 5
    assert counts[2] - counts[1] == counts[3] - counts[2] == 2


def test_a_shared_threshold_allocates_nothing_of_the_size_of_the_density() -> None:
    density = random_density(64, 3, 101, size=GRID.size)

    with OperationRecorder() as recorder:
        lower_partial_moment(density, 0.0, grid=GRID, order=3)

    assert recorder.elements < 30 * GRID.size + 2 * density[..., 0].numel()


def test_moments_leave_their_inputs_unchanged() -> None:
    density = random_density(3, size=GRID.size)
    threshold = torch.full((3,), 0.3, dtype=torch.float64)
    copies = density.clone(), threshold.clone()

    lower_partial_moment(density, threshold, grid=GRID, order=2)

    assert torch.equal(density, copies[0])
    assert torch.equal(threshold, copies[1])


def test_moments_reject_a_grid_of_another_size() -> None:
    with pytest.raises(ValueError, match=r"grid\.size = 13"):
        lower_partial_moment(torch.ones(12, dtype=torch.float64), 0.0, grid=GRID)


def test_moments_reject_a_grid_that_is_not_a_grid() -> None:
    with pytest.raises(TypeError, match="Grid"):
        lower_partial_moment(torch.ones(13), 0.0, grid=(-1.0, 2.0, 13))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("order", "error"), [(-1, ValueError), (1.0, TypeError), (True, TypeError)]
)
def test_moments_reject_an_invalid_order(order: object, error: type[Exception]) -> None:
    with pytest.raises(error, match="order"):
        lower_partial_moment(torch.ones(13), 0.0, grid=GRID, order=order)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("threshold", "error"),
    [
        (math.nan, ValueError),
        (math.inf, ValueError),
        (True, TypeError),
        ("0", TypeError),
    ],
)
def test_moments_reject_an_invalid_python_threshold(
    threshold: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match="threshold"):
        lower_partial_moment(torch.ones(13), threshold, grid=GRID)  # type: ignore[arg-type]


def test_moments_reject_a_threshold_of_another_dtype_or_device() -> None:
    density = torch.ones(13, dtype=torch.float64)

    with pytest.raises(TypeError, match="threshold of dtype"):
        lower_partial_moment(density, torch.tensor(0.0), grid=GRID)
    with pytest.raises(ValueError, match="threshold on"):
        lower_partial_moment(
            density, torch.tensor(0.0, dtype=torch.float64, device="meta"), grid=GRID
        )


def test_moments_reject_a_threshold_that_does_not_broadcast() -> None:
    density = torch.ones(2, 13, dtype=torch.float64)

    with pytest.raises(ValueError, match="broadcast"):
        lower_partial_moment(density, torch.zeros(3, dtype=torch.float64), grid=GRID)


def test_moments_reject_integer_densities_and_scalars() -> None:
    with pytest.raises(TypeError, match="floating-point"):
        lower_partial_moment(torch.ones(13, dtype=torch.int64), 0.0, grid=GRID)
    with pytest.raises(ValueError, match="scalar"):
        lower_partial_moment(torch.tensor(1.0), 0.0, grid=GRID)
