"""Tests for `tests/strategies.py`, the Hypothesis strategies of the games."""

from hypothesis import given, settings

from meanflux import SupplyNetwork
from tests.instances import (
    BATCHES,
    Instance,
    NetworkInstance,
    batch_key,
    batched_network_problem,
    batched_problem,
    network_key,
)
from tests.oracles import node_levels
from tests.strategies import (
    EXAMPLES,
    batches,
    instances,
    network_batches,
    network_instances,
    replay,
    suppliers,
)

# No draw here solves a game, so these tests take the examples of the
# active profile, not the tenth that the properties of the solvers take.


@given(supplier=suppliers())
def test_drawn_suppliers_are_trees_that_the_network_accepts(
    supplier: tuple[int | None, ...],
) -> None:
    network = SupplyNetwork(list(supplier))

    assert 1 <= network.num_nodes <= 4
    assert network.supplier == supplier
    assert supplier.count(None) == 1
    assert max(node_levels(supplier)) < network.num_nodes


def test_drawn_suppliers_reach_chains_distribution_networks_and_mixed_labels() -> None:
    shapes: set[object] = set()

    # The same draws on every run, so the shapes below are always reached.
    @settings(max_examples=400, derandomize=True, database=None)
    @given(supplier=suppliers())
    def collect(supplier: tuple[int | None, ...]) -> None:
        levels = node_levels(supplier)
        shapes.add((len(supplier), max(levels)))
        if levels != sorted(levels):
            shapes.add("unordered")

    collect()

    # One node, a serial chain of four nodes, a distribution network of
    # four, and a tree whose labels are not in level order.
    assert {(1, 0), (4, 3), (4, 1), "unordered"} <= shapes


@given(instance=instances())
def test_drawn_instances_build_a_problem(instance: Instance) -> None:
    problem = instance.problem()

    assert problem.num_nodes == 1
    assert 11 <= instance.size <= 31
    assert 2 <= instance.steps <= 4


@given(group=batches())
def test_drawn_batches_share_one_batch_key(group: tuple[Instance, ...]) -> None:
    assert 2 <= len(group) <= 3
    assert len({batch_key(item) for item in group}) == 1
    assert batched_problem(group).batch_shape == (len(group),)


@given(instance=network_instances())
def test_drawn_networks_put_games_of_one_key_on_a_tree(
    instance: NetworkInstance,
) -> None:
    assert len(instance.nodes) == len(instance.population_weight)
    assert len(instance.nodes) == instance.num_nodes
    assert len({batch_key(node) for node in instance.nodes}) == 1
    assert 0.5 <= instance.fill_factor <= 1.0
    assert all(0.25 <= weight <= 2.0 for weight in instance.population_weight)
    # Rationing is drawn for the order-rate game only.
    if instance.nodes[0].hamiltonian == "linear_quadratic":
        assert not instance.rationing
    assert instance.problem().num_nodes == instance.num_nodes


@given(group=network_batches())
def test_drawn_network_batches_share_one_network_key(
    group: tuple[NetworkInstance, ...],
) -> None:
    assert 2 <= len(group) <= 4
    assert len({network_key(item) for item in group}) == 1
    assert batched_network_problem(group).batch_shape == (len(group),)


def test_replay_adds_one_explicit_example_per_value() -> None:
    seen: list[tuple[Instance, ...]] = []

    @given(group=batches())
    @settings(max_examples=1)
    @replay("group", BATCHES)
    def collect(group: tuple[Instance, ...]) -> None:
        seen.append(group)

    collect()

    # The explicit examples run before the drawn one.
    assert len(seen) == len(BATCHES) + 1
    assert set(seen[: len(BATCHES)]) == set(BATCHES)


def test_properties_draw_a_tenth_of_the_examples_of_the_profile() -> None:
    assert max(1, settings().max_examples // 10) == EXAMPLES
