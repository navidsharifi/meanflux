"""Tests for `meanflux.core.network`."""

import copy
import random
from collections.abc import Callable

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from torch import nn

from meanflux import SupplyNetwork
from tests.fixture_types import HostSyncCounter
from tests.oracles import looped_customer_sum, node_levels
from tests.tolerances import rounding_tolerance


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

    assert [name for name, _ in network.named_buffers()] == ["edge_index"]
    assert list(network.parameters()) == []
    assert network.state_dict() == {}
    network.load_state_dict({})
    assert network.edge_index.tolist() == [[0, 0], [1, 2]]


def test_an_owner_registers_the_edges_once_and_moves_them(device: torch.device) -> None:
    owner = nn.ModuleDict({"network": SupplyNetwork.serial(3)})

    owner.to(device)

    assert [name for name, _ in owner.named_buffers()] == ["network.edge_index"]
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
