"""Tests for `meanflux.core.network`."""

import copy
import random
from collections.abc import Callable

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from torch import nn
from torch.autograd import gradcheck, gradgradcheck

from meanflux import SupplyNetwork
from tests.fixture_types import HostSyncCounter, OperationCounter
from tests.oracles import looped_customer_sum, looped_supplier_values, node_levels
from tests.tolerances import rounding_tolerance

BUFFERS = [
    "edge_index",
    "_customer_index",
    "_customer_row",
    "_row_supplier",
    "_supplier_slot",
]


@st.composite
def suppliers(draw: st.DrawFn, max_nodes: int = 60) -> list[int | None]:
    """Draw a random tree with random node labels.

    The node at position `i` of a hidden topological order is supplied by an
    earlier position, and a random permutation then assigns the labels.
    """
    num_nodes = draw(st.integers(min_value=1, max_value=max_nodes))
    parents = [draw(st.integers(0, position - 1)) for position in range(1, num_nodes)]
    labels = draw(st.permutations(range(num_nodes)))
    supplier: list[int | None] = [None] * num_nodes
    for position, parent in enumerate(parents, start=1):
        supplier[labels[position]] = labels[parent]
    return supplier


def test_serial_network_is_a_chain_from_the_root() -> None:
    network = SupplyNetwork.serial(4)

    assert network.supplier == (None, 0, 1, 2)
    assert network.num_nodes == 4
    assert network.root == 0
    assert network.level_sizes == (1, 1, 1, 1)
    assert network.edge_index.tolist() == [[0, 1, 2], [1, 2, 3]]


def test_distribution_network_branches_evenly_at_every_level() -> None:
    network = SupplyNetwork.distribution([3, 2])

    assert network.supplier == (None, 0, 0, 0, 1, 1, 2, 2, 3, 3)
    assert network.level_sizes == (1, 3, 6)
    assert network.edge_index.tolist() == [
        [0, 0, 0, 1, 1, 2, 2, 3, 3],
        [1, 2, 3, 4, 5, 6, 7, 8, 9],
    ]


@pytest.mark.parametrize(
    "network",
    [
        SupplyNetwork([None]),
        SupplyNetwork.serial(1),
        SupplyNetwork.distribution([]),
        SupplyNetwork.from_edges([]),
    ],
    ids=["constructor", "serial", "distribution", "from_edges"],
)
def test_single_node_network_has_no_edges(network: SupplyNetwork) -> None:
    assert network.supplier == (None,)
    assert network.root == 0
    assert network.level_sizes == (1,)
    assert network.edge_index.shape == (2, 0)
    assert network.edge_index.dtype == torch.int64


def test_root_may_carry_any_label() -> None:
    network = SupplyNetwork((1, None, 1, 0))

    assert network.root == 1
    assert network.level_sizes == (1, 2, 1)
    assert network.edge_index.tolist() == [[1, 1, 0], [0, 2, 3]]


@given(supplier=suppliers())
def test_edges_are_sorted_by_level_then_label(supplier: list[int | None]) -> None:
    network = SupplyNetwork(supplier)
    levels = node_levels(supplier)

    suppliers_row, customers_row = network.edge_index.tolist()
    expected_customers = sorted(
        (node for node in range(len(supplier)) if supplier[node] is not None),
        key=lambda node: (levels[node], node),
    )
    assert customers_row == expected_customers
    assert suppliers_row == [supplier[node] for node in customers_row]
    assert network.level_sizes == tuple(
        levels.count(level) for level in range(max(levels) + 1)
    )
    assert network.root == levels.index(0)


@given(supplier=suppliers())
def test_level_sizes_slice_the_edges_into_one_block_per_level(
    supplier: list[int | None],
) -> None:
    network = SupplyNetwork(supplier)
    levels = node_levels(supplier)
    sizes = network.level_sizes

    for level in range(1, len(sizes)):
        block = network.edge_index[:, sum(sizes[1:level]) : sum(sizes[1 : level + 1])]
        assert {levels[node] for node in block[1].tolist()} == {level}
        assert {levels[node] for node in block[0].tolist()} == {level - 1}


@given(supplier=suppliers(), seed=st.integers(min_value=0))
def test_from_edges_in_any_order_equals_the_supplier_list(
    supplier: list[int | None], seed: int
) -> None:
    edges = [(node, w) for w, node in enumerate(supplier) if node is not None]
    random.Random(seed).shuffle(edges)

    network = SupplyNetwork.from_edges(edges)

    assert network.supplier == tuple(supplier)
    assert torch.equal(network.edge_index, SupplyNetwork(supplier).edge_index)


def test_edge_index_sums_customer_values_at_their_supplier(
    device: torch.device, dtype: torch.dtype
) -> None:
    supplier = [3, 3, 0, None, 0, 1, 1]
    network = SupplyNetwork(supplier, device=device)
    values = torch.rand(2, 5, len(supplier), dtype=dtype, device=device)
    suppliers_row, customers_row = network.edge_index

    total = values.new_zeros(values.shape).index_add(
        -1, suppliers_row, values.index_select(-1, customers_row)
    )

    expected = looped_customer_sum(supplier, values)
    tolerance = rounding_tolerance(dtype)
    torch.testing.assert_close(total, expected, rtol=tolerance, atol=tolerance)


def test_edge_index_lives_on_the_requested_device(device: torch.device) -> None:
    networks = [
        SupplyNetwork([None, 0], device=device),
        SupplyNetwork.serial(3, device=device),
        SupplyNetwork.distribution([2], device=device),
        SupplyNetwork.from_edges([(0, 1)], device=device),
    ]

    for network in networks:
        assert network.edge_index.device.type == device.type
        assert network.edge_index.dtype == torch.int64


def test_to_moves_the_edges_and_keeps_their_integer_dtype(
    device: torch.device, dtype: torch.dtype
) -> None:
    network = SupplyNetwork.serial(4)

    network.to(device)
    assert network.edge_index.device.type == device.type
    network.to(dtype)
    network.half()
    assert network.edge_index.dtype == torch.int64
    assert network.edge_index.tolist() == [[0, 1, 2], [1, 2, 3]]


def test_topology_is_a_buffer_outside_the_state_dict() -> None:
    network = SupplyNetwork.distribution([2])

    assert [name for name, _ in network.named_buffers()] == BUFFERS
    assert list(network.parameters()) == []
    assert network.state_dict() == {}
    network.load_state_dict({})
    assert network.edge_index.tolist() == [[0, 0], [1, 2]]


def test_an_owner_registers_the_edges_once_and_moves_them(device: torch.device) -> None:
    owner = nn.ModuleDict({"network": SupplyNetwork.serial(3)})

    owner.to(device)

    assert [name for name, _ in owner.named_buffers()] == [
        f"network.{name}" for name in BUFFERS
    ]
    assert owner.state_dict() == {}
    network = owner["network"]
    assert isinstance(network, SupplyNetwork)
    assert network.edge_index.device.type == device.type


def test_copy_keeps_the_topology_in_new_storage() -> None:
    network = SupplyNetwork.distribution([2, 3])

    duplicate = copy.deepcopy(network)

    assert duplicate.supplier == network.supplier
    assert duplicate.level_sizes == network.level_sizes
    assert torch.equal(duplicate.edge_index, network.edge_index)
    assert duplicate.edge_index.data_ptr() != network.edge_index.data_ptr()


def test_construction_and_move_never_synchronise(
    host_sync_counter: HostSyncCounter, device: torch.device
) -> None:
    with host_sync_counter() as syncs:
        network = SupplyNetwork.distribution([3, 4], device=device)
        SupplyNetwork.from_edges([(0, 1), (0, 2)], device=device)
        network.to(device)
        _ = network.num_nodes, network.root, network.level_sizes, repr(network)

    assert syncs == []


def test_repr_shows_the_size_of_the_network() -> None:
    assert repr(SupplyNetwork.distribution([2, 2])) == (
        "SupplyNetwork(num_nodes=7, root=0, num_levels=3)"
    )


@pytest.mark.parametrize("name", ["supplier", "num_nodes", "root", "level_sizes"])
def test_topology_metadata_is_read_only(name: str) -> None:
    network = SupplyNetwork.serial(2)

    with pytest.raises(AttributeError):
        setattr(network, name, 0)


@pytest.mark.parametrize(
    ("supplier", "error", "match"),
    [
        ([], ValueError, "at least one node"),
        ([None, None], ValueError, "exactly one root"),
        ([1, 0], ValueError, "exactly one root"),
        ([None, 2, 1], ValueError, r"nodes \[1, 2\] cannot be reached"),
        ([None, 1], ValueError, "supply itself"),
        ([None, 2], ValueError, r"supplier\[1\] in \[0, 2\)"),
        ([None, -1], ValueError, r"supplier\[1\] in \[0, 2\)"),
        ([None, 0.0], TypeError, r"supplier\[1\]"),
        ([None, True], TypeError, r"supplier\[1\]"),
        ([None, torch.tensor(0)], TypeError, r"supplier\[1\]"),
    ],
)
def test_constructor_rejects_lists_that_are_not_trees(
    supplier: list[object], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        SupplyNetwork(supplier)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("edges", "error", "match"),
    [
        ([(0, 1), (2, 1)], ValueError, "one supplier per node"),
        ([(0, 1), (0, 1)], ValueError, "one supplier per node"),
        ([(0, 1), (1, 0)], ValueError, "cycle"),
        ([(0, 0)], ValueError, "supply itself"),
        ([(0, 2)], ValueError, r"customer in \[0, 2\)"),
        ([(-1, 1)], ValueError, r"supplier in \[0, 2\)"),
        ([(0.0, 1)], TypeError, "supplier"),
    ],
)
def test_from_edges_rejects_edges_that_are_not_a_tree(
    edges: list[tuple[object, object]], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        SupplyNetwork.from_edges(edges)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("factory", "error", "match"),
    [
        (lambda: SupplyNetwork.serial(0), ValueError, "num_nodes >= 1"),
        (lambda: SupplyNetwork.serial(2.0), TypeError, "num_nodes"),  # type: ignore[arg-type]
        (lambda: SupplyNetwork.serial(True), TypeError, "num_nodes"),
        (lambda: SupplyNetwork.distribution([2, 0]), ValueError, r"branching\[1\]"),
        (lambda: SupplyNetwork.distribution([1.5]), TypeError, r"branching\[0\]"),  # type: ignore[list-item]
    ],
    ids=[
        "serial-zero",
        "serial-float",
        "serial-bool",
        "branching-zero",
        "branching-float",
    ],
)
def test_factories_reject_invalid_sizes(
    factory: Callable[[], SupplyNetwork], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        factory()


# `sum_customers` adds a per-node quantity over the customers of every node,
# in a fixed order, so that repeated runs agree bit for bit.


@given(supplier=suppliers())
def test_sum_customers_equals_the_looped_sum(supplier: list[int | None]) -> None:
    network = SupplyNetwork(supplier)
    generator = torch.Generator().manual_seed(len(supplier))
    values = torch.randn(2, 3, len(supplier), generator=generator, dtype=torch.float64)

    total = network.sum_customers(values)

    expected = looped_customer_sum(supplier, values)
    tolerance = rounding_tolerance(torch.float64)
    torch.testing.assert_close(total, expected, rtol=tolerance, atol=tolerance)


def test_sum_customers_of_small_networks_is_exact() -> None:
    values = torch.tensor([1.0, 2.0, 4.0, 8.0])

    assert SupplyNetwork.serial(4).sum_customers(values).tolist() == [
        2.0,
        4.0,
        8.0,
        0.0,
    ]
    assert SupplyNetwork.distribution([3]).sum_customers(values).tolist() == [
        14.0,
        0.0,
        0.0,
        0.0,
    ]
    assert SupplyNetwork([1, None, 1, 0]).sum_customers(values).tolist() == [
        8.0,
        5.0,
        0.0,
        0.0,
    ]


def test_sum_customers_of_a_single_node_is_zero(device: torch.device) -> None:
    network = SupplyNetwork([None], device=device)
    values = torch.rand(5, 1, device=device)

    assert torch.equal(network.sum_customers(values), torch.zeros_like(values))


def test_sum_customers_preserves_shape_device_and_dtype(
    device: torch.device, dtype: torch.dtype
) -> None:
    supplier = [3, 3, 0, None, 0, 1, 1]
    network = SupplyNetwork(supplier, device=device)
    values = torch.rand(2, 5, len(supplier), dtype=dtype, device=device)

    total = network.sum_customers(values)

    assert total.shape == values.shape
    assert total.dtype == dtype
    assert total.device.type == device.type
    tolerance = rounding_tolerance(dtype)
    torch.testing.assert_close(
        total, looped_customer_sum(supplier, values), rtol=tolerance, atol=tolerance
    )


def test_sum_customers_agrees_with_a_scatter_add_over_the_edges(
    device: torch.device, dtype: torch.dtype
) -> None:
    network = SupplyNetwork.distribution([4, 5], device=device)
    values = torch.rand(8, network.num_nodes, dtype=dtype, device=device)
    suppliers_row, customers_row = network.edge_index

    scattered = values.new_zeros(values.shape).index_add(
        -1, suppliers_row, values.index_select(-1, customers_row)
    )

    tolerance = rounding_tolerance(dtype)
    torch.testing.assert_close(
        network.sum_customers(values), scattered, rtol=tolerance, atol=tolerance
    )


def test_batched_sum_customers_equals_looped_sums() -> None:
    network = SupplyNetwork.distribution([2, 3])
    values = torch.rand(4, 2, network.num_nodes, dtype=torch.float64)

    batched = network.sum_customers(values)

    for first in range(4):
        for second in range(2):
            single = network.sum_customers(values[first, second])
            assert torch.equal(batched[first, second], single)


def test_repeated_sums_and_their_gradients_are_bitwise_equal(
    device: torch.device, dtype: torch.dtype
) -> None:
    # One node with 2000 customers, the case in which the order of a
    # scatter-add is not fixed on a GPU.
    network = SupplyNetwork.distribution([2000], device=device)
    values = torch.rand(16, network.num_nodes, dtype=dtype, device=device)
    values.requires_grad_()
    weights = torch.rand(network.num_nodes, dtype=dtype, device=device)

    def run() -> tuple[torch.Tensor, torch.Tensor]:
        total = network.sum_customers(values)
        (gradient,) = torch.autograd.grad((total * weights).sum(), values)
        return total, gradient

    first, second = run(), run()

    assert torch.equal(first[0], second[0])
    assert torch.equal(first[1], second[1])


@given(supplier=suppliers(max_nodes=20))
def test_sum_customers_is_the_adjoint_of_reading_the_supplier(
    supplier: list[int | None],
) -> None:
    network = SupplyNetwork(supplier)
    generator = torch.Generator().manual_seed(len(supplier))
    values, weights = torch.randn(
        2, len(supplier), generator=generator, dtype=torch.float64
    )
    left = torch.dot(network.sum_customers(values), weights)
    right = torch.dot(values, network.gather_supplier(weights))

    torch.testing.assert_close(left, right, rtol=1e-12, atol=1e-12)


def test_gradient_of_sum_customers_is_the_weight_of_the_supplier() -> None:
    supplier = [3, 3, 0, None, 0, 1, 1]
    network = SupplyNetwork(supplier)
    values = torch.rand(len(supplier), dtype=torch.float64, requires_grad=True)
    weights = torch.arange(1.0, 8.0, dtype=torch.float64)

    (network.sum_customers(values) * weights).sum().backward()

    expected = [0.0 if node is None else float(weights[node]) for node in supplier]
    assert values.grad is not None
    assert values.grad.tolist() == expected


def test_sum_customers_passes_the_first_and_second_order_checks() -> None:
    network = SupplyNetwork([3, 3, 0, None, 0, 1, 1])
    values = torch.rand(2, 7, dtype=torch.float64, requires_grad=True)

    def weighted(values: torch.Tensor) -> torch.Tensor:
        return network.sum_customers(values).square()

    assert gradcheck(weighted, (values,), check_forward_ad=True)
    assert gradgradcheck(weighted, (values,), check_fwd_over_rev=True)


def test_vmap_of_sum_customers_equals_the_batched_sum() -> None:
    network = SupplyNetwork.distribution([2, 2])
    values = torch.rand(5, network.num_nodes, dtype=torch.float64)

    mapped = torch.func.vmap(network.sum_customers)(values)

    assert torch.equal(mapped, network.sum_customers(values))


def test_half_precision_sums_are_computed_in_float32(
    half_dtype: torch.dtype,
) -> None:
    network = SupplyNetwork.distribution([64])
    values = torch.full((network.num_nodes,), 0.1, dtype=half_dtype)

    total = network.sum_customers(values)

    assert total.dtype == half_dtype
    exact = (64.0 * values[0].to(torch.float32)).to(half_dtype)
    assert total[0] == exact


def test_sum_customers_never_synchronises_and_costs_five_operations(
    host_sync_counter: HostSyncCounter,
    operation_counter: OperationCounter,
    device: torch.device,
) -> None:
    network = SupplyNetwork.distribution([3, 4], device=device)
    values = torch.rand(6, network.num_nodes, device=device)

    with host_sync_counter() as syncs:
        network.sum_customers(values)
    with operation_counter() as operations:
        network.sum_customers(values)

    assert syncs == []
    # Two paddings, two gathers and one sum.
    assert len(operations) == 5


def test_sum_customers_leaves_its_input_unchanged() -> None:
    network = SupplyNetwork.serial(5)
    values = torch.rand(3, 5)
    copy, version = values.clone(), values._version

    network.sum_customers(values)

    assert torch.equal(values, copy)
    assert values._version == version


@pytest.mark.parametrize(
    ("values", "error", "match"),
    [
        (torch.ones(4), ValueError, r"\(\*batch, 3\)"),
        (torch.ones(2, 3, 5), ValueError, r"\(\*batch, 3\)"),
        (torch.tensor(1.0), ValueError, r"\(\*batch, 3\)"),
        (torch.ones(3, dtype=torch.int64), TypeError, "floating-point"),
    ],
    ids=["too-long", "wrong-last-dimension", "scalar", "integer"],
)
def test_sum_customers_rejects_values_of_the_wrong_shape_or_dtype(
    values: torch.Tensor, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        SupplyNetwork.serial(3).sum_customers(values)


# Reading the supplier, the adjoint of the sum over the customers, with a
# gradient that is deterministic as well.


@given(supplier=suppliers())
def test_gather_supplier_equals_the_looped_read(supplier: list[int | None]) -> None:
    network = SupplyNetwork(supplier)
    generator = torch.Generator().manual_seed(len(supplier))
    values = torch.randn(2, 3, len(supplier), generator=generator, dtype=torch.float64)

    read = network.gather_supplier(values)

    assert torch.equal(read, looped_supplier_values(supplier, values))


def test_gather_supplier_of_small_networks_is_exact() -> None:
    values = torch.tensor([1.0, 2.0, 4.0, 8.0])

    assert SupplyNetwork.serial(4).gather_supplier(values).tolist() == [
        0.0,
        1.0,
        2.0,
        4.0,
    ]
    assert SupplyNetwork.distribution([3]).gather_supplier(values).tolist() == [
        0.0,
        1.0,
        1.0,
        1.0,
    ]
    assert SupplyNetwork([1, None, 1, 0]).gather_supplier(values).tolist() == [
        2.0,
        0.0,
        2.0,
        1.0,
    ]


def test_gather_supplier_of_a_single_node_is_zero(device: torch.device) -> None:
    network = SupplyNetwork([None], device=device)
    values = torch.rand(5, 1, device=device)

    assert torch.equal(network.gather_supplier(values), torch.zeros_like(values))


def test_gather_supplier_preserves_shape_device_and_dtype(
    device: torch.device, dtype: torch.dtype
) -> None:
    supplier = [3, 3, 0, None, 0, 1, 1]
    network = SupplyNetwork(supplier, device=device)
    values = torch.rand(2, 5, len(supplier), dtype=dtype, device=device)

    read = network.gather_supplier(values)

    assert read.shape == values.shape
    assert read.dtype == dtype
    assert read.device.type == device.type
    assert torch.equal(read, looped_supplier_values(supplier, values))


def test_batched_gather_supplier_equals_looped_reads() -> None:
    network = SupplyNetwork.distribution([2, 3])
    values = torch.rand(4, 2, network.num_nodes, dtype=torch.float64)

    batched = network.gather_supplier(values)

    for first in range(4):
        for second in range(2):
            single = network.gather_supplier(values[first, second])
            assert torch.equal(batched[first, second], single)


def test_repeated_reads_and_their_gradients_are_bitwise_equal(
    device: torch.device, dtype: torch.dtype
) -> None:
    # One supplier read by 2000 customers, whose gradient a scatter-add
    # would add in no fixed order on a GPU.
    network = SupplyNetwork.distribution([2000], device=device)
    values = torch.rand(16, network.num_nodes, dtype=dtype, device=device)
    values.requires_grad_()
    weights = torch.rand(network.num_nodes, dtype=dtype, device=device)

    def run() -> tuple[torch.Tensor, torch.Tensor]:
        read = network.gather_supplier(values)
        (gradient,) = torch.autograd.grad((read * weights).sum(), values)
        return read, gradient

    first, second = run(), run()

    assert torch.equal(first[0], second[0])
    assert torch.equal(first[1], second[1])
    torch.testing.assert_close(
        first[1],
        network.sum_customers(weights.expand_as(values)),
        rtol=rounding_tolerance(dtype),
        atol=rounding_tolerance(dtype),
    )


def test_gather_supplier_passes_the_first_and_second_order_checks() -> None:
    network = SupplyNetwork([3, 3, 0, None, 0, 1, 1])
    values = torch.rand(2, 7, dtype=torch.float64, requires_grad=True)
    weights = torch.rand(7, dtype=torch.float64)

    def weighted(values: torch.Tensor) -> torch.Tensor:
        return network.gather_supplier(values) * weights

    assert gradcheck(weighted, (values,), check_forward_ad=True)
    assert gradgradcheck(weighted, (values,), check_fwd_over_rev=True)


def test_vmap_of_gather_supplier_equals_the_batched_read() -> None:
    network = SupplyNetwork.distribution([2, 2])
    values = torch.rand(5, network.num_nodes, dtype=torch.float64)

    mapped = torch.func.vmap(network.gather_supplier)(values)

    assert torch.equal(mapped, network.gather_supplier(values))


def test_half_precision_reads_return_the_input_dtype(half_dtype: torch.dtype) -> None:
    network = SupplyNetwork.serial(3)
    values = torch.tensor([0.1, 0.2, 0.3], dtype=half_dtype)

    read = network.gather_supplier(values)

    assert read.dtype == half_dtype
    assert torch.equal(read, torch.stack([values.new_zeros(()), values[0], values[1]]))


def test_gather_supplier_never_synchronises_and_costs_five_operations(
    host_sync_counter: HostSyncCounter,
    operation_counter: OperationCounter,
    device: torch.device,
) -> None:
    network = SupplyNetwork.distribution([3, 4], device=device)
    values = torch.rand(6, network.num_nodes, device=device)

    with host_sync_counter() as syncs:
        network.gather_supplier(values)
    with operation_counter() as operations:
        network.gather_supplier(values)

    assert syncs == []
    # Two gathers, the repetition over the slots (a copy and its view) and
    # one padding.
    assert len(operations) == 5


def test_gather_supplier_leaves_its_input_unchanged() -> None:
    network = SupplyNetwork.serial(5)
    values = torch.rand(3, 5)
    copy, version = values.clone(), values._version

    network.gather_supplier(values)

    assert torch.equal(values, copy)
    assert values._version == version


@pytest.mark.parametrize(
    ("values", "error", "match"),
    [
        (torch.ones(4), ValueError, r"\(\*batch, 3\)"),
        (torch.ones(2, 3, 5), ValueError, r"\(\*batch, 3\)"),
        (torch.tensor(1.0), ValueError, r"\(\*batch, 3\)"),
        (torch.ones(3, dtype=torch.int64), TypeError, "floating-point"),
    ],
    ids=["too-long", "wrong-last-dimension", "scalar", "integer"],
)
def test_gather_supplier_rejects_values_of_the_wrong_shape_or_dtype(
    values: torch.Tensor, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        SupplyNetwork.serial(3).gather_supplier(values)
