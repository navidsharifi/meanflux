"""Tests for `meanflux.coupling.local`.

The cell averages are checked against the density they are read from, and
the discrete monotonicity pairing against its closed form. The solver
tests of the game with this coupling are in `tests/solvers/test_fixed_point.py`.
"""

import itertools
import math

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from torch import nn
from torch.autograd import gradcheck, gradgradcheck

from meanflux import Grid, LocalCouplingCost
from meanflux.numerics import midpoint
from tests.fixture_types import HostSyncCounter, OperationCounter

GRID = Grid(lower=-2.0, upper=4.0, size=13)

# Tensor operations of one call, the grid points and one product, pinned (see
# `test_operation_count_is_fixed`).
OPERATIONS = 2


def random_density(*batch: int, generator_seed: int = 0) -> torch.Tensor:
    """Return nonnegative densities of mass one on `GRID`."""
    generator = torch.Generator().manual_seed(generator_seed)
    density = torch.rand(*batch, GRID.size, generator=generator, dtype=torch.float64)
    return density / midpoint(density, spacing=GRID.spacing).unsqueeze(-1)


def test_cell_averages_are_the_cost_times_the_density(
    device: torch.device, dtype: torch.dtype
) -> None:
    congestion_cost = torch.tensor([0.5, 2.0, 0.0], dtype=dtype, device=device)
    density = random_density(4, 3).to(dtype=dtype, device=device)

    cost = LocalCouplingCost(congestion_cost)(density, grid=GRID)

    assert cost.dtype == dtype
    assert cost.device == density.device
    torch.testing.assert_close(cost, congestion_cost[:, None] * density)


def test_cost_vanishes_where_the_density_vanishes() -> None:
    density = torch.zeros(1, GRID.size, dtype=torch.float64)
    density[0, 4] = 1.0 / GRID.spacing

    cost = LocalCouplingCost(3.0, dtype=torch.float64)(density, grid=GRID)

    assert int((cost != 0).sum()) == 1
    torch.testing.assert_close(
        cost[0, 4], torch.tensor(3.0 / GRID.spacing, dtype=torch.float64)
    )


@given(seed=st.integers(0, 2**31 - 1), congestion_cost=st.floats(0.0, 5.0))
def test_monotonicity_pairing_is_the_cost_times_the_squared_distance(
    seed: int, congestion_cost: float
) -> None:
    first, second = random_density(2, generator_seed=seed)
    coupling_cost = LocalCouplingCost(congestion_cost, dtype=torch.float64)

    difference = coupling_cost(first[None], grid=GRID) - coupling_cost(
        second[None], grid=GRID
    )
    pairing = midpoint(difference[0] * (first - second), spacing=GRID.spacing)

    expected = congestion_cost * midpoint((first - second) ** 2, spacing=GRID.spacing)
    assert float((pairing - expected).abs()) <= 1e-12 * max(1.0, float(expected))
    assert float(pairing) >= 0.0


def test_batched_cost_equals_looped_costs() -> None:
    density = random_density(4, 3)
    congestion_cost = torch.rand(4, 3, dtype=torch.float64)

    batched = LocalCouplingCost(congestion_cost)(density, grid=GRID)

    for scenario, node in itertools.product(range(4), range(3)):
        looped = LocalCouplingCost(congestion_cost[scenario, node])(
            density[scenario, node][None], grid=GRID
        )
        torch.testing.assert_close(batched[scenario, node], looped[0])


def test_coefficient_and_density_broadcast() -> None:
    density = random_density(5, 1)
    coupling_cost = LocalCouplingCost(torch.ones(2, 1, 1, dtype=torch.float64))

    assert coupling_cost(density, grid=GRID).shape == (2, 5, 1, GRID.size)


def test_gradients_with_respect_to_every_input() -> None:
    density = random_density(2, 1).requires_grad_()
    congestion_cost = torch.tensor([1.5], dtype=torch.float64, requires_grad=True)

    def cost(*inputs: torch.Tensor) -> torch.Tensor:
        value: torch.Tensor = LocalCouplingCost(inputs[1])(inputs[0], grid=GRID)
        return value

    arguments = (density, congestion_cost)
    assert gradcheck(cost, arguments)
    assert gradgradcheck(cost, arguments)


def test_parameters_receive_gradients() -> None:
    congestion_cost = nn.Parameter(torch.tensor([0.5], dtype=torch.float64))
    coupling_cost = LocalCouplingCost(congestion_cost)

    coupling_cost(random_density(1), grid=GRID).sum().backward()

    assert congestion_cost.grad is not None
    torch.testing.assert_close(
        congestion_cost.grad, random_density(1).sum(dim=-1, keepdim=False)
    )


def test_cost_under_vmap_equals_the_batched_cost() -> None:
    density = random_density(4, 3)
    coupling_cost = LocalCouplingCost(1.5, dtype=torch.float64)

    mapped = torch.func.vmap(lambda m: coupling_cost(m, grid=GRID))(density)

    torch.testing.assert_close(mapped, coupling_cost(density, grid=GRID))


def test_cost_never_reads_the_device(host_sync_counter: HostSyncCounter) -> None:
    density = random_density(4, 3).requires_grad_()
    coupling_cost = LocalCouplingCost(1.5, dtype=torch.float64)

    with host_sync_counter() as syncs:
        cost = coupling_cost(density, grid=GRID)
        torch.autograd.grad(cost.sum(), density)

    assert syncs == []


def test_operation_count_is_fixed(operation_counter: OperationCounter) -> None:
    density = random_density(64, 3)
    coupling_cost = LocalCouplingCost(1.5, dtype=torch.float64)

    with operation_counter() as operations:
        coupling_cost(density, grid=GRID)

    assert len(operations) == OPERATIONS


@pytest.mark.parametrize("value", [-1.0, math.nan, math.inf])
def test_validation_rejects_values_out_of_range(value: float) -> None:
    congestion_cost = torch.tensor(value)
    LocalCouplingCost(congestion_cost)

    with pytest.raises(
        ValueError, match="congestion_cost to be finite and nonnegative"
    ):
        LocalCouplingCost(congestion_cost, validate=True)


def test_constructor_rejects_bad_metadata() -> None:
    with pytest.raises(TypeError, match="floating"):
        LocalCouplingCost(torch.tensor(1))
    with pytest.raises(TypeError, match="real number"):
        LocalCouplingCost("1.0")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        LocalCouplingCost(math.inf)
