"""Tests for `meanflux.coupling.rationing`.

On a grid whose cells have a face at zero, the stockout probability is the
plain sum of the cells below zero, so the fill factor is checked against a
loop over the nodes. A cell that holds zero inside is checked against the
part of it below zero, and the fill factor enters the HJB step as the
fraction of the orders that arrive.
"""

import itertools
from typing import Any

import pytest
import torch
from torch.autograd import gradcheck, gradgradcheck

from meanflux import Grid, OrderRateHamiltonian, SupplyNetwork
from meanflux.coupling import fill_factor
from meanflux.numerics import hjb_step, midpoint
from tests.fixture_types import HostSyncCounter, OperationCounter
from tests.oracles import looped_supplier_values
from tests.tolerances import rounding_tolerance

# Cells of width 0.5 with faces at -2, -1.5, ..., 0, ..., 4.5.
GRID = Grid(lower=-1.75, upper=4.25, size=13)
BELOW_ZERO = 4

# Tensor operations of one call, pinned (see `test_operation_count_is_fixed`):
# ten of the lower partial moment at a Python threshold, five of
# `SupplyNetwork.gather_supplier` and the subtraction from one.
OPERATIONS = 16

NETWORKS: dict[str, list[int | None]] = {
    "single": [None],
    "serial": [None, 0, 1, 2],
    "distribution": [None, 0, 0, 1, 1, 1, 2, 2, 2],
    "irregular": [1, None, 1, 0, 0, 2],
}


def random_density(nodes: int, *batch: int, seed: int = 0) -> torch.Tensor:
    """Return nonnegative densities of mass one on `GRID`."""
    generator = torch.Generator().manual_seed(seed)
    density = torch.rand(
        *batch, nodes, GRID.size, generator=generator, dtype=torch.float64
    )
    return density / midpoint(density, spacing=GRID.spacing).unsqueeze(-1)


def looped_fill_factor(
    supplier: list[int | None], density: torch.Tensor
) -> torch.Tensor:
    """Return one minus the mass of the supplier below zero, node by node."""
    stockout = GRID.spacing * density[..., :BELOW_ZERO].sum(dim=-1)
    return 1.0 - looped_supplier_values(supplier, stockout)


# Values.


@pytest.mark.parametrize("supplier", NETWORKS.values(), ids=NETWORKS.keys())
def test_fill_factor_is_one_minus_the_stockout_of_the_supplier(
    supplier: list[int | None],
) -> None:
    density = random_density(len(supplier), 3)

    rationed = fill_factor(density, network=SupplyNetwork(supplier), grid=GRID)

    tolerance = rounding_tolerance(torch.float64)
    torch.testing.assert_close(
        rationed,
        looped_fill_factor(supplier, density),
        rtol=tolerance,
        atol=tolerance,
    )


@pytest.mark.parametrize("supplier", NETWORKS.values(), ids=NETWORKS.keys())
def test_the_root_is_not_rationed_and_every_fill_factor_lies_in_the_unit_interval(
    supplier: list[int | None],
) -> None:
    network = SupplyNetwork(supplier)
    # Mass between zero and one, all of it below zero in the first scenario.
    density = random_density(len(supplier), 4) * torch.rand(
        4, 1, 1, dtype=torch.float64
    )
    density[0, :, BELOW_ZERO:] = 0.0

    rationed = fill_factor(density, network=network, grid=GRID)

    assert bool((rationed[..., network.root] == 1.0).all())
    assert bool((rationed >= 0.0).all())
    assert bool((rationed <= 1.0).all())


def test_a_supplier_without_stockouts_fills_every_order() -> None:
    density = random_density(4, 2)
    density[..., :BELOW_ZERO] = 0.0

    rationed = fill_factor(density, network=SupplyNetwork.serial(4), grid=GRID)

    assert torch.equal(rationed, torch.ones_like(rationed))


def test_a_cell_around_zero_counts_with_its_part_below_zero() -> None:
    # Cells of width 1 with faces at -1.25, -0.25, 0.75, ..., so zero lies
    # a quarter of the way into the cell of the point 0.25.
    grid = Grid(lower=-0.75, upper=2.25, size=4)
    density = torch.tensor(
        [[0.0, 0.8, 0.2, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=torch.float64
    )

    rationed = fill_factor(density, network=SupplyNetwork.serial(2), grid=grid)

    expected = torch.tensor([1.0, 1.0 - 0.25 * 0.8], dtype=torch.float64)
    torch.testing.assert_close(rationed, expected, rtol=0.0, atol=1e-15)


# A firm pays for the orders it places, but only the fraction that its
# supplier fills arrives, so rationing raises its cost to go.
def test_rationing_raises_the_value_of_the_hjb_step() -> None:
    network = SupplyNetwork.serial(2)
    density = random_density(2)
    hamiltonian = OrderRateHamiltonian(1.0, 0.5, 4.0, dtype=torch.float64)
    points = GRID.points(dtype=torch.float64)
    terminal = (0.3 * (points - 1.0) ** 2).expand(2, GRID.size)
    options: dict[str, Any] = {
        "hamiltonian": hamiltonian,
        "demand": torch.tensor([0.8, 0.8], dtype=torch.float64),
        "diffusion": torch.tensor([0.125, 0.125], dtype=torch.float64),
        "step_size": 0.1,
        "spacing": GRID.spacing,
    }
    cost = hamiltonian.running_cost(GRID).expand(2, GRID.size)
    rationed = fill_factor(density, network=network, grid=GRID)

    with_rationing = hjb_step(terminal, cost, **options, fill_factor=rationed)
    without = hjb_step(terminal, cost, **options)

    assert 0.0 < float(rationed[1]) < 1.0
    torch.testing.assert_close(with_rationing[0], without[0], rtol=0.0, atol=0.0)
    assert bool((with_rationing[1] >= without[1]).all())
    assert bool((with_rationing[1] > without[1]).any())


def test_a_trajectory_with_time_before_the_nodes_equals_one_call_per_time() -> None:
    network = SupplyNetwork(NETWORKS["irregular"])
    density = random_density(network.num_nodes, 2, 5)
    trajectory = density.movedim(-3, -2)

    rationed = fill_factor(trajectory.movedim(-2, -3), network=network, grid=GRID)

    expected = torch.stack(
        [
            fill_factor(trajectory[..., time, :], network=network, grid=GRID)
            for time in range(5)
        ],
        dim=-2,
    )
    torch.testing.assert_close(rationed, expected, rtol=0.0, atol=1e-15)


# Batches, devices and dtypes.


def test_batched_fill_factor_equals_looped_calls() -> None:
    network = SupplyNetwork(NETWORKS["distribution"])
    density = random_density(network.num_nodes, 3, 2)

    rationed = fill_factor(density, network=network, grid=GRID)

    for index in itertools.product(range(3), range(2)):
        alone = fill_factor(density[index], network=network, grid=GRID)
        torch.testing.assert_close(rationed[index], alone, rtol=0.0, atol=1e-15)


def test_fill_factor_preserves_device_and_dtype(
    device: torch.device, dtype: torch.dtype
) -> None:
    supplier = NETWORKS["serial"]
    density = random_density(len(supplier), 2)
    network = SupplyNetwork(supplier, device=device)

    rationed = fill_factor(density.to(device, dtype), network=network, grid=GRID)

    assert rationed.device.type == device.type
    assert rationed.dtype == dtype
    tolerance = rounding_tolerance(dtype)
    torch.testing.assert_close(
        rationed.cpu().double(),
        looped_fill_factor(supplier, density),
        rtol=tolerance,
        atol=tolerance,
    )


def test_half_precision_is_computed_in_float32(half_dtype: torch.dtype) -> None:
    network = SupplyNetwork.serial(3)
    density = random_density(3).to(half_dtype)

    rationed = fill_factor(density, network=network, grid=GRID)

    expected = fill_factor(density.float(), network=network, grid=GRID)
    assert rationed.dtype == half_dtype
    assert torch.equal(rationed, expected.to(half_dtype))


# Gradients and transforms.


def test_gradients_of_first_and_second_order() -> None:
    network = SupplyNetwork(NETWORKS["irregular"])
    density = random_density(network.num_nodes, 2, seed=1).requires_grad_()

    def rationed(density: torch.Tensor) -> torch.Tensor:
        return fill_factor(density, network=network, grid=GRID)

    assert gradcheck(rationed, (density,), check_forward_ad=True)
    assert gradgradcheck(rationed, (density,), check_fwd_over_rev=True)


def test_fill_factor_under_vmap_equals_the_batched_fill_factor() -> None:
    network = SupplyNetwork(NETWORKS["distribution"])
    density = random_density(network.num_nodes, 4)

    mapped = torch.func.vmap(
        lambda density: fill_factor(density, network=network, grid=GRID)
    )(density)

    assert torch.equal(mapped, fill_factor(density, network=network, grid=GRID))


def test_repeated_gradients_are_bitwise_equal(device: torch.device) -> None:
    # One supplier rations 500 customers, whose gradients reach it together.
    network = SupplyNetwork.distribution([500], device=device)
    density = random_density(network.num_nodes, 4).to(device).requires_grad_()
    weights = torch.rand(network.num_nodes, dtype=torch.float64, device=device)

    def gradient() -> torch.Tensor:
        rationed = fill_factor(density, network=network, grid=GRID)
        (result,) = torch.autograd.grad((rationed * weights).sum(), density)
        return result

    assert torch.equal(gradient(), gradient())


# Budgets.


def test_fill_factor_never_reads_the_device(host_sync_counter: HostSyncCounter) -> None:
    network = SupplyNetwork(NETWORKS["irregular"])
    density = random_density(network.num_nodes, 2).requires_grad_()

    with host_sync_counter() as syncs:
        rationed = fill_factor(density, network=network, grid=GRID)
        torch.autograd.grad(rationed.sum(), density)

    assert syncs == []


def test_operation_count_is_fixed(operation_counter: OperationCounter) -> None:
    network = SupplyNetwork(NETWORKS["distribution"])
    density = random_density(network.num_nodes, 64)

    with operation_counter() as operations:
        fill_factor(density, network=network, grid=GRID)

    assert len(operations) == OPERATIONS


def test_fill_factor_leaves_its_input_unchanged() -> None:
    density = random_density(4, 2)
    copy, version = density.clone(), density._version

    fill_factor(density, network=SupplyNetwork.serial(4), grid=GRID)

    assert torch.equal(density, copy)
    assert density._version == version


# Validation.


def test_arguments_are_validated() -> None:
    network = SupplyNetwork.serial(4)
    density = random_density(4, 2)

    with pytest.raises(TypeError, match="SupplyNetwork"):
        fill_factor(density, network=[None, 0], grid=GRID)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Grid"):
        fill_factor(density, network=network, grid=GRID.size)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="floating"):
        fill_factor(density.long(), network=network, grid=GRID)
    with pytest.raises(ValueError, match="network on meta"):
        fill_factor(density.to("meta"), network=network, grid=GRID)
    for wrong in (density[..., :3, :], density[..., :5], density[0, 0]):
        with pytest.raises(ValueError, match=r"\(\*batch, 4, 13\)"):
            fill_factor(wrong, network=network, grid=GRID)
