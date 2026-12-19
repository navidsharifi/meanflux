"""Tests for `meanflux.coupling.demand`.

The order flow is checked against a loop over the customers of every node,
against the closed form of a constant order rate, and against the balance
of orders and demand in the stationary state of `meanflux.ErgodicSolver`,
which holds to first order in the grid spacing.
"""

import itertools
import math
from dataclasses import replace
from typing import Any

import pytest
import torch
from torch.autograd import gradcheck, gradgradcheck

from meanflux import ErgodicSolver, Grid, SupplyNetwork
from meanflux.coupling import order_flow
from meanflux.numerics import midpoint
from tests.fixture_types import HostSyncCounter, OperationCounter
from tests.instances import CONGESTION
from tests.oracles import looped_customer_sum
from tests.tolerances import rounding_tolerance

GRID = Grid(lower=-2.0, upper=4.0, size=13)

# Tensor operations of one call with a tensor weight, pinned (see
# `test_operation_count_is_fixed`): the batched product and its view, the
# weight, the spacing, and the five of `SupplyNetwork.sum_customers`.
OPERATIONS = 9

NETWORKS: dict[str, list[int | None]] = {
    "single": [None],
    "serial": [None, 0, 1, 2],
    "distribution": [None, 0, 0, 1, 1, 1, 2, 2, 2],
    "irregular": [1, None, 1, 0, 0, 2],
}


def random_inputs(
    supplier: list[int | None], *batch: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return order rates, densities and population weights of the nodes."""
    generator = torch.Generator().manual_seed(seed)
    nodes = len(supplier)
    options: dict[str, Any] = {"generator": generator, "dtype": torch.float64}
    order_rate = torch.rand(*batch, nodes, GRID.size, **options)
    density = torch.rand(*batch, nodes, GRID.size, **options)
    density = density / midpoint(density, spacing=GRID.spacing).unsqueeze(-1)
    weight = 0.5 + torch.rand(*batch, nodes, **options)
    return order_rate, density, weight


def looped_order_flow(
    supplier: list[int | None],
    order_rate: torch.Tensor,
    density: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Weight the orders of every node and add them at its supplier, node by node."""
    orders = weight * GRID.spacing * (order_rate * density).sum(dim=-1)
    return looped_customer_sum(supplier, orders)


# Values.


@pytest.mark.parametrize("supplier", NETWORKS.values(), ids=NETWORKS.keys())
def test_order_flow_equals_the_looped_sum_over_the_customers(
    supplier: list[int | None],
) -> None:
    order_rate, density, weight = random_inputs(supplier, 3)

    flow = order_flow(
        order_rate,
        density,
        network=SupplyNetwork(supplier),
        grid=GRID,
        population_weight=weight,
    )

    expected = looped_order_flow(supplier, order_rate, density, weight)
    tolerance = rounding_tolerance(torch.float64)
    torch.testing.assert_close(flow, expected, rtol=tolerance, atol=tolerance)


def test_a_constant_order_rate_gives_the_weighted_mass_of_the_customers() -> None:
    network = SupplyNetwork.distribution([2])
    rates = torch.tensor([3.0, 2.0, 0.5], dtype=torch.float64)
    masses = torch.tensor([1.0, 0.5, 2.0], dtype=torch.float64)
    weights = torch.tensor([7.0, 4.0, 0.25], dtype=torch.float64)
    order_rate = rates[:, None].expand(3, GRID.size)
    density = (masses / (GRID.size * GRID.spacing))[:, None].expand(3, GRID.size)

    flow = order_flow(
        order_rate, density, network=network, grid=GRID, population_weight=weights
    )

    # 4 * 2 * 0.5 + 0.25 * 0.5 * 2 at the root, nothing at the two leaves.
    expected = torch.tensor([4.25, 0.0, 0.0], dtype=torch.float64)
    torch.testing.assert_close(flow, expected, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize("supplier", NETWORKS.values(), ids=NETWORKS.keys())
def test_every_order_reaches_one_supplier_and_leaves_face_none(
    supplier: list[int | None],
) -> None:
    order_rate, density, weight = random_inputs(supplier, 2)
    network = SupplyNetwork(supplier)

    flow = order_flow(
        order_rate, density, network=network, grid=GRID, population_weight=weight
    )

    orders = weight * midpoint(order_rate * density, spacing=GRID.spacing)
    root = network.root
    tolerance = rounding_tolerance(torch.float64)
    torch.testing.assert_close(
        flow.sum(dim=-1),
        orders.sum(dim=-1) - orders[..., root],
        rtol=tolerance,
        atol=tolerance,
    )
    leaves = [node for node in range(len(supplier)) if node not in supplier]
    assert bool((flow[..., leaves] == 0).all())


# In the stationary state the mean inventory does not move, so the orders of
# a firm balance its demand. The order rate at the central difference and the
# reflecting ends leave an error of first order in the grid spacing.
def test_stationary_orders_balance_the_demand_at_first_order() -> None:
    errors = []
    for size in (81, 161):
        game = replace(CONGESTION, size=size)
        result = ErgodicSolver(tol=1e-11).solve(game.ergodic_problem())
        assert bool(result.status.converged)
        # A retailer of node 1 with as many firms as its supplier passes its
        # orders to node 0.
        rates = torch.cat([torch.zeros_like(result.order_rate), result.order_rate])
        densities = torch.cat([result.density, result.density])
        flow = order_flow(
            rates, densities, network=SupplyNetwork.serial(2), grid=game.grid
        )
        errors.append(abs(float(flow[0]) - game.demand))

    assert errors[1] < 0.02
    assert 1.8 < errors[0] / errors[1] < 2.6


def test_a_trajectory_with_time_before_the_nodes_equals_one_call_per_time() -> None:
    supplier = NETWORKS["serial"]
    network = SupplyNetwork(supplier)
    order_rate, density, weight = random_inputs(supplier, 2, 5)
    # Trajectories in the layout of a result, (*batch, V, Nt + 1, Nx).
    rates, densities = order_rate.movedim(-3, -2), density.movedim(-3, -2)

    flow = order_flow(
        rates.movedim(-2, -3),
        densities.movedim(-2, -3),
        network=network,
        grid=GRID,
        population_weight=weight[:, :1],
    )

    expected = torch.stack(
        [
            order_flow(
                rates[..., time, :],
                densities[..., time, :],
                network=network,
                grid=GRID,
                population_weight=weight[:, 0],
            )
            for time in range(5)
        ],
        dim=-2,
    )
    torch.testing.assert_close(flow, expected, rtol=0.0, atol=1e-15)


# Batches, broadcasting, devices and dtypes.


def test_batched_order_flow_equals_looped_calls() -> None:
    supplier = NETWORKS["irregular"]
    network = SupplyNetwork(supplier)
    order_rate, density, weight = random_inputs(supplier, 3, 2)

    flow = order_flow(
        order_rate, density, network=network, grid=GRID, population_weight=weight
    )

    for index in itertools.product(range(3), range(2)):
        alone = order_flow(
            order_rate[index],
            density[index],
            network=network,
            grid=GRID,
            population_weight=weight[index],
        )
        torch.testing.assert_close(flow[index], alone, rtol=0.0, atol=1e-15)


def test_inputs_and_the_population_weight_broadcast() -> None:
    supplier = NETWORKS["distribution"]
    network = SupplyNetwork(supplier)
    order_rate, density, _ = random_inputs(supplier, 4)
    shared_rate = order_rate[0]

    scalar = order_flow(
        shared_rate, density, network=network, grid=GRID, population_weight=1.5
    )
    full = order_flow(
        shared_rate.expand_as(density),
        density,
        network=network,
        grid=GRID,
        population_weight=torch.full((4, len(supplier)), 1.5, dtype=torch.float64),
    )

    assert scalar.shape == (4, len(supplier))
    torch.testing.assert_close(scalar, full, rtol=0.0, atol=1e-15)


def test_order_flow_preserves_device_and_dtype(
    device: torch.device, dtype: torch.dtype
) -> None:
    supplier = NETWORKS["serial"]
    order_rate, density, weight = random_inputs(supplier, 2)
    network = SupplyNetwork(supplier).to(device)

    flow = order_flow(
        order_rate.to(device, dtype),
        density.to(device, dtype),
        network=network,
        grid=GRID,
        population_weight=weight.to(device, dtype),
    )

    assert flow.device.type == device.type
    assert flow.dtype == dtype
    expected = looped_order_flow(supplier, order_rate, density, weight)
    tolerance = rounding_tolerance(dtype)
    torch.testing.assert_close(
        flow.cpu().double(), expected, rtol=tolerance, atol=tolerance
    )


def test_half_precision_is_summed_in_float32(half_dtype: torch.dtype) -> None:
    supplier = NETWORKS["serial"]
    network = SupplyNetwork(supplier)
    order_rate, density, weight = (
        tensor.to(half_dtype) for tensor in random_inputs(supplier, 2)
    )

    flow = order_flow(
        order_rate, density, network=network, grid=GRID, population_weight=weight
    )

    expected = order_flow(
        order_rate.float(),
        density.float(),
        network=network,
        grid=GRID,
        population_weight=weight.float(),
    )
    assert flow.dtype == half_dtype
    torch.testing.assert_close(flow, expected.to(half_dtype), rtol=0.0, atol=0.0)


# Gradients and transforms.


def test_gradients_with_respect_to_every_input() -> None:
    supplier = NETWORKS["irregular"]
    network = SupplyNetwork(supplier)
    inputs = tuple(
        tensor.requires_grad_() for tensor in random_inputs(supplier, 2, seed=1)
    )

    def flow(
        order_rate: torch.Tensor, density: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        return order_flow(
            order_rate, density, network=network, grid=GRID, population_weight=weight
        )

    assert gradcheck(flow, inputs)
    assert gradgradcheck(flow, inputs)


def test_order_flow_under_vmap_equals_the_batched_flow() -> None:
    supplier = NETWORKS["distribution"]
    network = SupplyNetwork(supplier)
    order_rate, density, weight = random_inputs(supplier, 4)

    def flow(
        order_rate: torch.Tensor, density: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        return order_flow(
            order_rate, density, network=network, grid=GRID, population_weight=weight
        )

    mapped = torch.func.vmap(flow)(order_rate, density, weight)

    torch.testing.assert_close(
        mapped, flow(order_rate, density, weight), rtol=0.0, atol=1e-15
    )


# Budgets.


def test_order_flow_never_reads_the_device(host_sync_counter: HostSyncCounter) -> None:
    supplier = NETWORKS["irregular"]
    network = SupplyNetwork(supplier)
    inputs = tuple(tensor.requires_grad_() for tensor in random_inputs(supplier, 2))

    with host_sync_counter() as syncs:
        flow = order_flow(
            inputs[0],
            inputs[1],
            network=network,
            grid=GRID,
            population_weight=inputs[2],
        )
        torch.autograd.grad(flow.sum(), inputs)

    assert syncs == []


def test_operation_count_is_fixed(operation_counter: OperationCounter) -> None:
    supplier = NETWORKS["distribution"]
    network = SupplyNetwork(supplier)
    order_rate, density, weight = random_inputs(supplier, 64)

    with operation_counter() as operations:
        order_flow(
            order_rate, density, network=network, grid=GRID, population_weight=weight
        )

    assert len(operations) == OPERATIONS


def test_order_flow_leaves_its_inputs_unchanged() -> None:
    supplier = NETWORKS["serial"]
    inputs = random_inputs(supplier, 2)
    copies = [tensor.clone() for tensor in inputs]

    order_flow(
        inputs[0],
        inputs[1],
        network=SupplyNetwork(supplier),
        grid=GRID,
        population_weight=inputs[2],
    )

    for tensor, copy in zip(inputs, copies, strict=True):
        assert torch.equal(tensor, copy)


# Validation.


def test_arguments_are_validated() -> None:
    supplier = NETWORKS["serial"]
    network = SupplyNetwork(supplier)
    order_rate, density, weight = random_inputs(supplier, 2)
    call: dict[str, Any] = {"network": network, "grid": GRID}

    with pytest.raises(TypeError, match="SupplyNetwork"):
        order_flow(order_rate, density, network=supplier, grid=GRID)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Grid"):
        order_flow(order_rate, density, network=network, grid=GRID.size)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="one dtype"):
        order_flow(order_rate, density.float(), **call)
    with pytest.raises(TypeError, match="floating"):
        order_flow(order_rate.long(), density.long(), **call)
    with pytest.raises(TypeError, match="one dtype"):
        order_flow(order_rate, density, **call, population_weight=weight.float())
    with pytest.raises(TypeError, match="real number"):
        order_flow(order_rate, density, **call, population_weight="1")  # type: ignore[arg-type]
    for value in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="population_weight"):
            order_flow(order_rate, density, **call, population_weight=value)
    with pytest.raises(ValueError, match="device"):
        order_flow(order_rate, density.to("meta"), **call)
    with pytest.raises(ValueError, match="network on meta"):
        order_flow(order_rate.to("meta"), density.to("meta"), **call)
    with pytest.raises(ValueError, match="broadcast"):
        order_flow(order_rate, density[:1, :2], **call)
    with pytest.raises(ValueError, match="broadcast"):
        order_flow(order_rate, density, **call, population_weight=weight[..., :2])
    with pytest.raises(ValueError, match=r"\(\*batch, 4, 13\)"):
        order_flow(order_rate[..., :3, :], density[..., :3, :], **call)
    with pytest.raises(ValueError, match=r"\(\*batch, 4, 13\)"):
        order_flow(order_rate[..., :5], density[..., :5], **call)
    with pytest.raises(ValueError, match=r"\(\*batch, 4, 13\)"):
        order_flow(order_rate[0, 0], density[0, 0], **call)
