"""Tests for `meanflux.core.grid`."""

import dataclasses
import math

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from meanflux import Grid, TimeGrid
from tests.fixture_types import HostSyncCounter
from tests.tolerances import rounding_tolerance

BOUNDS = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False)
LENGTHS = st.floats(min_value=1e-3, max_value=1e6, allow_nan=False)


def test_grid_points_span_the_interval_uniformly(
    device: torch.device, dtype: torch.dtype
) -> None:
    grid = Grid(lower=-20.0, upper=60.0, size=401)

    points = grid.points(dtype=dtype, device=device)

    assert points.shape == (401,)
    assert points.dtype == dtype
    assert points.device.type == device.type
    expected = -20.0 + 0.2 * torch.arange(401, dtype=dtype, device=device)
    tolerance = 80.0 * rounding_tolerance(dtype)
    torch.testing.assert_close(points, expected, rtol=0.0, atol=tolerance)


def test_grid_end_points_are_exact(dtype: torch.dtype) -> None:
    grid = Grid(lower=-0.3, upper=0.7, size=11)

    points = grid.points(dtype=dtype)

    assert points[0] == torch.tensor(-0.3, dtype=dtype)
    assert points[-1] == torch.tensor(0.7, dtype=dtype)


def test_grid_spacing_is_the_distance_between_neighbours() -> None:
    grid = Grid(lower=-1.0, upper=3.0, size=9)

    assert grid.spacing == 0.5
    assert isinstance(grid.spacing, float)
    differences = grid.points(dtype=torch.float64).diff()
    torch.testing.assert_close(differences, torch.full_like(differences, 0.5))


def test_grid_with_two_points_holds_the_bounds() -> None:
    grid = Grid(lower=0.0, upper=1.0, size=2)

    assert grid.spacing == 1.0
    assert grid.points().tolist() == [0.0, 1.0]


def test_grid_points_follow_the_default_dtype_of_pytorch() -> None:
    assert Grid(0.0, 1.0, 3).points().dtype == torch.get_default_dtype()


def test_grid_stores_integer_bounds_as_floats() -> None:
    grid = Grid(lower=-2, upper=2, size=5)

    assert isinstance(grid.lower, float)
    assert isinstance(grid.upper, float)
    assert grid == Grid(-2.0, 2.0, 5)


def test_grid_is_immutable_and_compares_by_value() -> None:
    grid = Grid(0.0, 1.0, 5)

    with pytest.raises(dataclasses.FrozenInstanceError):
        grid.size = 7  # type: ignore[misc]
    assert grid == Grid(0.0, 1.0, 5)
    assert grid != Grid(0.0, 1.0, 6)
    assert len({grid, Grid(0.0, 1.0, 5), Grid(0.0, 2.0, 5)}) == 2
    assert dataclasses.replace(grid, size=9) == Grid(0.0, 1.0, 9)


def test_grid_construction_and_points_never_synchronise(
    host_sync_counter: HostSyncCounter, device: torch.device
) -> None:
    with host_sync_counter() as syncs:
        grid = Grid(-1.0, 1.0, 33)
        grid.points(device=device)
        time_grid = TimeGrid(1.0, 8)
        time_grid.times(device=device)
        _ = grid.spacing, time_grid.step_size, time_grid.size

    assert syncs == []


@given(lower=BOUNDS, length=LENGTHS, size=st.integers(min_value=2, max_value=2000))
def test_grid_points_are_strictly_increasing(
    lower: float, length: float, size: int
) -> None:
    grid = Grid(lower, lower + length, size)

    points = grid.points(dtype=torch.float64)

    assert points.shape == (size,)
    assert bool((points.diff() > 0).all())
    # `lower + length` is rounded, so the reference is the stored interval.
    assert math.isclose(
        grid.spacing * (size - 1), grid.upper - grid.lower, rel_tol=1e-12
    )


@pytest.mark.parametrize(
    ("lower", "upper", "size", "error", "match"),
    [
        ("0", 1.0, 5, TypeError, "lower"),
        (0.0, None, 5, TypeError, "upper"),
        (True, 1.0, 5, TypeError, "lower"),
        (torch.tensor(0.0), 1.0, 5, TypeError, "lower"),
        (0.0, 1.0, 5.0, TypeError, "size"),
        (0.0, 1.0, True, TypeError, "size"),
        (math.nan, 1.0, 5, ValueError, "finite"),
        (0.0, math.inf, 5, ValueError, "finite"),
        (1.0, 1.0, 5, ValueError, "lower < upper"),
        (2.0, 1.0, 5, ValueError, "lower < upper"),
        (0.0, 1.0, 1, ValueError, "size >= 2"),
        (0.0, 1.0, -3, ValueError, "size >= 2"),
    ],
)
def test_grid_rejects_invalid_arguments(
    lower: object, upper: object, size: object, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        Grid(lower, upper, size)  # type: ignore[arg-type]


def test_time_grid_times_span_the_horizon_uniformly(
    device: torch.device, dtype: torch.dtype
) -> None:
    time_grid = TimeGrid(horizon=4.0, steps=400)

    times = time_grid.times(dtype=dtype, device=device)

    assert times.shape == (401,)
    assert times.dtype == dtype
    assert times.device.type == device.type
    expected = 0.01 * torch.arange(401, dtype=dtype, device=device)
    tolerance = 4.0 * rounding_tolerance(dtype)
    torch.testing.assert_close(times, expected, rtol=0.0, atol=tolerance)


def test_time_grid_end_points_are_exact(dtype: torch.dtype) -> None:
    times = TimeGrid(horizon=0.7, steps=7).times(dtype=dtype)

    assert times[0] == 0
    assert times[-1] == torch.tensor(0.7, dtype=dtype)


def test_time_grid_step_size_and_size() -> None:
    time_grid = TimeGrid(horizon=2.0, steps=4)

    assert time_grid.step_size == 0.5
    assert isinstance(time_grid.step_size, float)
    assert time_grid.size == 5


def test_time_grid_with_one_step_holds_both_ends() -> None:
    time_grid = TimeGrid(horizon=3.0, steps=1)

    assert time_grid.step_size == 3.0
    assert time_grid.times().tolist() == [0.0, 3.0]


def test_time_grid_times_follow_the_default_dtype_of_pytorch() -> None:
    assert TimeGrid(1.0, 2).times().dtype == torch.get_default_dtype()


def test_time_grid_is_immutable_and_compares_by_value() -> None:
    time_grid = TimeGrid(horizon=1, steps=10)

    with pytest.raises(dataclasses.FrozenInstanceError):
        time_grid.steps = 20  # type: ignore[misc]
    assert isinstance(time_grid.horizon, float)
    assert time_grid == TimeGrid(1.0, 10)
    assert hash(time_grid) == hash(TimeGrid(1.0, 10))
    assert time_grid != TimeGrid(1.0, 11)


@given(horizon=LENGTHS, steps=st.integers(min_value=1, max_value=2000))
def test_time_grid_times_are_strictly_increasing(horizon: float, steps: int) -> None:
    time_grid = TimeGrid(horizon, steps)

    times = time_grid.times(dtype=torch.float64)

    assert times.shape == (steps + 1,)
    assert bool((times.diff() > 0).all())
    assert math.isclose(time_grid.step_size * steps, horizon, rel_tol=1e-12)


@pytest.mark.parametrize(
    ("horizon", "steps", "error", "match"),
    [
        ("1", 5, TypeError, "horizon"),
        (False, 5, TypeError, "horizon"),
        (torch.tensor(1.0), 5, TypeError, "horizon"),
        (1.0, 5.0, TypeError, "steps"),
        (1.0, None, TypeError, "steps"),
        (math.inf, 5, ValueError, "finite"),
        (math.nan, 5, ValueError, "finite"),
        (0.0, 5, ValueError, "horizon > 0"),
        (-1.0, 5, ValueError, "horizon > 0"),
        (1.0, 0, ValueError, "steps >= 1"),
    ],
)
def test_time_grid_rejects_invalid_arguments(
    horizon: object, steps: object, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        TimeGrid(horizon, steps)  # type: ignore[arg-type]
