"""Tests for `tests/instances.py`, the named games shared by the tests."""

import inspect
from dataclasses import replace
from typing import Any

import pytest
import torch

from meanflux import (
    ErgodicProblem,
    FiniteHorizonProblem,
    LinearQuadraticHamiltonian,
    LocalCouplingCost,
    MeanTargetCouplingCost,
    OrderRateHamiltonian,
)
from meanflux.numerics import midpoint
from tests.instances import (
    BATCHES,
    CONGESTED_CHAIN,
    CONGESTION,
    ERGODIC_MEAN_TARGET_GAME,
    INSTANCES,
    LABELLED_TREE,
    MEAN_TARGET,
    MEAN_TARGET_GAME,
    NETWORK_BATCHES,
    NETWORK_INSTANCES,
    NEWSVENDOR_NODES,
    SATURATING_TARGET_GAME,
    SERIAL_CHAIN,
    Instance,
    NetworkInstance,
    SaturatingTargetCouplingCost,
    batch_key,
    batched_ergodic_network_problem,
    batched_network_problem,
    batched_problem,
    network_key,
    newsvendor_problem,
    rebuilt,
    relabelled_supplier,
    saturating_target_problem,
    with_density_guess,
)
from tests.oracles import (
    ergodic_linear_quadratic_equilibrium,
    gaussian_density,
    linear_quadratic_equilibrium,
    node_levels,
    saturating_target_equilibria,
)
from tests.tolerances import rounding_tolerance


def test_instance_names_are_unique() -> None:
    names = [instance.name for instance in INSTANCES]

    assert len(set(names)) == len(names)


@pytest.mark.parametrize("instance", INSTANCES, ids=lambda item: item.name)
def test_every_instance_builds_a_problem_with_a_density_of_mass_one(
    instance: Instance,
) -> None:
    problem = instance.problem()

    assert problem.batch_shape == ()
    assert (problem.coupling_cost is None) == (instance.coupling is None)
    density = problem.initial_density
    assert bool((density >= 0).all())
    torch.testing.assert_close(
        midpoint(density, spacing=instance.grid.spacing),
        torch.ones((), dtype=torch.float64),
        rtol=0.0,
        atol=rounding_tolerance(torch.float64),
    )


@pytest.mark.parametrize("instance", INSTANCES, ids=lambda item: item.name)
def test_every_instance_builds_the_stationary_game_of_its_node(
    instance: Instance,
) -> None:
    finite, ergodic = instance.problem(), instance.ergodic_problem(dtype=torch.float32)

    assert ergodic.grid == finite.grid
    assert ergodic.batch_shape == ()
    assert type(ergodic.hamiltonian) is type(finite.hamiltonian)
    assert type(ergodic.coupling_cost) is type(finite.coupling_cost)
    assert ergodic.demand.dtype == torch.float32
    for name in ("demand", "volatility"):
        torch.testing.assert_close(
            getattr(ergodic, name), getattr(finite, name).float()
        )


def test_a_zero_variance_puts_the_mass_in_the_nearest_cell() -> None:
    instance = replace(MEAN_TARGET, initial_variance=0.0, initial_mean=0.4)

    density = instance.initial_density()

    points = instance.grid.points(dtype=torch.float64)
    assert int(torch.count_nonzero(density)) == 1
    assert float(points[density.argmax()]) == pytest.approx(0.3)


def test_mean_target_instance_is_the_game_of_the_closed_form() -> None:
    problem = MEAN_TARGET.problem()

    hamiltonian = problem.hamiltonian
    coupling = problem.coupling_cost
    assert isinstance(hamiltonian, LinearQuadraticHamiltonian)
    assert isinstance(coupling, MeanTargetCouplingCost)
    assert float(hamiltonian.target) == MEAN_TARGET_GAME["target"]
    assert float(coupling.mean_weight) == MEAN_TARGET_GAME["mean_weight"]
    assert float(problem.demand) == MEAN_TARGET_GAME["demand"]


def test_mean_target_games_hold_the_keywords_of_their_closed_forms() -> None:
    finite = inspect.signature(linear_quadratic_equilibrium).parameters
    ergodic = inspect.signature(ergodic_linear_quadratic_equilibrium).parameters

    assert set(MEAN_TARGET_GAME) <= set(finite)
    assert set(ERGODIC_MEAN_TARGET_GAME) == set(ergodic)
    for key, value in ERGODIC_MEAN_TARGET_GAME.items():
        assert MEAN_TARGET_GAME[key] == value


def test_saturating_game_holds_the_keywords_of_its_closed_form() -> None:
    keywords = inspect.signature(saturating_target_equilibria).parameters

    # The target of the Hamiltonian is the argument that the tests move.
    assert set(SATURATING_TARGET_GAME) | {"target"} == set(keywords)


def test_saturating_problem_is_built_from_the_game() -> None:
    target = torch.tensor([[-1.0], [2.0]], dtype=torch.float64)
    problem = saturating_target_problem(target, size=41)
    hamiltonian, coupling = problem.hamiltonian, problem.coupling_cost

    assert isinstance(hamiltonian, LinearQuadraticHamiltonian)
    assert isinstance(coupling, SaturatingTargetCouplingCost)
    assert problem.batch_shape == (2,)
    assert problem.density_guess is None
    assert float(coupling.amplitude) == SATURATING_TARGET_GAME["amplitude"]
    assert float(coupling.steepness) == SATURATING_TARGET_GAME["steepness"]
    assert float(problem.volatility) == SATURATING_TARGET_GAME["volatility"]
    assert float(hamiltonian.deviation_cost) == SATURATING_TARGET_GAME["deviation_cost"]


@pytest.mark.parametrize("mean", [-1.5, 0.0, 0.4, 3.0])
def test_saturating_cost_is_the_mean_target_cost_at_the_saturated_target(
    mean: float,
) -> None:
    game = SATURATING_TARGET_GAME
    grid = saturating_target_problem(0.0, size=161).grid
    points = grid.points(dtype=torch.float64)
    density = gaussian_density(points, grid.spacing, mean=mean, deviation=0.7)
    density = density.unsqueeze(0)
    discrete_mean = float(midpoint(points * density, spacing=grid.spacing))
    saturated = game["amplitude"] * torch.tanh(
        torch.tensor(game["steepness"] * discrete_mean, dtype=torch.float64)
    )
    coupling = SaturatingTargetCouplingCost(
        game["coupling_deviation_cost"],
        game["amplitude"],
        game["steepness"],
        dtype=torch.float64,
    )

    cost = coupling(density, grid=grid)

    # A constant target is the mean-target cost with the density of a
    # point mass in its place, so the formula is checked directly.
    deviation = points - saturated
    expected = (
        0.5
        * game["coupling_deviation_cost"]
        * (deviation * deviation + grid.spacing**2 / 12.0)
    )
    torch.testing.assert_close(cost, expected.unsqueeze(0), rtol=0.0, atol=1e-13)


def test_a_problem_with_a_guess_shares_the_data_of_the_problem() -> None:
    finite = MEAN_TARGET.problem()
    ergodic = MEAN_TARGET.ergodic_problem()
    trajectory = torch.zeros(1, finite.time_grid.size, finite.grid.size).double()
    density = torch.zeros(1, ergodic.grid.size, dtype=torch.float64)

    guessed = with_density_guess(finite, trajectory)
    stationary = with_density_guess(ergodic, density)

    assert guessed.density_guess is trajectory
    assert stationary.density_guess is density
    assert type(guessed) is type(finite)
    assert type(stationary) is type(ergodic)
    for name, tensor in finite.state_dict(keep_vars=True).items():
        assert guessed.get_buffer(name) is tensor, name
    for name, tensor in ergodic.state_dict(keep_vars=True).items():
        assert stationary.get_buffer(name) is tensor, name
    assert guessed.time_grid == finite.time_grid
    assert guessed.rationing is finite.rationing


def test_batches_group_every_pair_of_instances_with_one_key() -> None:
    grouped = {instance.name for group in BATCHES for instance in group}

    for group in BATCHES:
        assert len({batch_key(instance) for instance in group}) == 1
    for instance in INSTANCES:
        partners = [
            other
            for other in INSTANCES
            if other is not instance and batch_key(other) == batch_key(instance)
        ]
        assert (instance.name in grouped) == bool(partners)


def test_batched_problem_holds_one_scenario_per_instance() -> None:
    group = BATCHES[0]

    problem = batched_problem(group)

    assert problem.batch_shape == (len(group),)
    for index, instance in enumerate(group):
        alone = instance.problem()
        torch.testing.assert_close(
            problem.initial_density[index], alone.initial_density.unsqueeze(0)
        )
        assert float(problem.demand[index]) == instance.demand


def test_batched_problem_rejects_instances_with_different_keys() -> None:
    with pytest.raises(ValueError, match="batch key"):
        batched_problem([MEAN_TARGET, replace(MEAN_TARGET, steps=3)])


@pytest.mark.parametrize(
    ("coupling", "kind", "cost"),
    [
        (None, None, type(None)),
        ((2.0, 0.5), "mean_target", MeanTargetCouplingCost),
        (2.0, "local", LocalCouplingCost),
    ],
)
def test_coupling_of_an_instance_gives_its_kind_and_cost(
    coupling: tuple[float, float] | float | None, kind: str | None, cost: type
) -> None:
    instance = replace(MEAN_TARGET, coupling=coupling)

    assert instance.coupling_kind == kind
    assert isinstance(instance.problem().coupling_cost, cost)


def test_batched_problem_stacks_the_congestion_costs() -> None:
    group = [CONGESTION, replace(CONGESTION, coupling=0.5)]

    coupling_cost = batched_problem(group).coupling_cost

    assert isinstance(coupling_cost, LocalCouplingCost)
    assert coupling_cost.congestion_cost.flatten().tolist() == [2.0, 0.5]


def test_instances_of_different_coupling_kinds_have_different_keys() -> None:
    keys = {
        batch_key(replace(MEAN_TARGET, coupling=coupling))
        for coupling in (None, (2.0, 0.5), 2.0)
    }

    assert len(keys) == 3


def test_newsvendor_problem_holds_one_scenario_per_cost_pair() -> None:
    problem = newsvendor_problem([(0.2, 2.0), (1.0, 1.0)], size=37)
    hamiltonian = problem.hamiltonian
    assert isinstance(hamiltonian, OrderRateHamiltonian)

    assert problem.batch_shape == (2,)
    assert problem.num_nodes == len(NEWSVENDOR_NODES["demand"])
    assert (problem.grid.lower, problem.grid.upper, problem.grid.size) == (
        -8.0,
        10.0,
        37,
    )
    assert hamiltonian.holding_cost.tolist() == [[0.2] * 4, [1.0] * 4]
    assert hamiltonian.backlog_cost.tolist() == [[2.0] * 4, [1.0] * 4]
    for name, tensor in (
        ("ordering_cost", hamiltonian.ordering_cost),
        ("demand", problem.demand),
        ("volatility", problem.volatility),
        ("fill_factor", problem.fill_factor),
    ):
        assert tensor.dtype == torch.float64
        assert tensor.tolist() == [list(NEWSVENDOR_NODES[name])] * 2


# A problem with some arguments replaced.


def test_a_rebuilt_problem_replaces_the_given_arguments_only() -> None:
    finite = SERIAL_CHAIN.problem()
    ergodic = SERIAL_CHAIN.ergodic_problem()
    volatility = torch.full((3,), 0.9, dtype=torch.float64)

    changed = rebuilt(finite, volatility=volatility, rationing=False)
    stationary = rebuilt(ergodic, network=None)

    assert isinstance(changed, FiniteHorizonProblem)
    assert isinstance(stationary, ErgodicProblem)
    assert changed.volatility is volatility
    assert changed.rationing is False
    assert changed.network is finite.network
    assert changed.time_grid == finite.time_grid
    assert stationary.network is None
    for name, tensor in finite.state_dict(keep_vars=True).items():
        if name != "volatility":
            assert changed.get_buffer(name) is tensor, name
    for name, tensor in ergodic.state_dict(keep_vars=True).items():
        if not name.startswith("network."):
            assert stationary.get_buffer(name) is tensor, name


# Networks.


def test_network_instance_names_are_unique() -> None:
    names = [instance.name for instance in NETWORK_INSTANCES]

    assert len(set(names)) == len(names)


@pytest.mark.parametrize("instance", NETWORK_INSTANCES, ids=lambda item: item.name)
def test_every_network_instance_builds_both_problems_of_its_nodes(
    instance: NetworkInstance,
) -> None:
    nodes, size = instance.num_nodes, instance.grid.size
    steps = instance.nodes[0].steps

    finite = instance.problem()
    ergodic = instance.ergodic_problem()

    for problem in (finite, ergodic):
        assert problem.batch_shape == ()
        assert problem.num_nodes == nodes
        assert problem.network is not None
        assert problem.network.supplier == instance.supplier
        assert problem.rationing is instance.rationing
        assert problem.population_weight.tolist() == list(instance.population_weight)
        assert problem.volatility.tolist() == [
            node.volatility for node in instance.nodes
        ]
    assert finite.time_grid.steps == steps
    assert finite.demand.shape == (nodes, 1)
    assert finite.fill_factor.shape == (nodes, 1)
    assert ergodic.demand.tolist() == [node.demand for node in instance.nodes]
    assert ergodic.fill_factor.tolist() == [instance.fill_factor] * nodes
    assert finite.initial_density.shape == (nodes, size)
    mass = midpoint(finite.initial_density, spacing=instance.grid.spacing)
    torch.testing.assert_close(
        mass, torch.ones_like(mass), rtol=0.0, atol=rounding_tolerance(torch.float64)
    )
    for node, game in enumerate(instance.nodes):
        assert torch.equal(finite.initial_density[node], game.initial_density())


def test_the_named_networks_cover_the_structural_boundaries() -> None:
    by_name = {instance.name: instance for instance in NETWORK_INSTANCES}
    depths = {name: max(node_levels(item.supplier)) for name, item in by_name.items()}

    assert depths["single_node"] == 0
    assert depths["distribution"] == 1
    assert depths["serial_chain"] == by_name["serial_chain"].num_nodes - 1
    # The levels of the labelled tree do not follow its labels.
    levels = node_levels(LABELLED_TREE.supplier)
    assert levels != sorted(levels)
    assert not by_name["without_rationing"].rationing
    assert by_name["supplier_in_backlog"].nodes[0].initial_mean < 0
    assert isinstance(CONGESTED_CHAIN.problem().coupling_cost, LocalCouplingCost)
    assert isinstance(
        by_name["returns"].problem().hamiltonian, LinearQuadraticHamiltonian
    )


def test_relabelled_supplier_renames_every_node_and_its_supplier() -> None:
    # The chain 0 -> 1 -> 2 with node 0 renamed 2, node 1 renamed 0 and
    # node 2 renamed 1 is the chain 2 -> 0 -> 1.
    assert relabelled_supplier((None, 0, 1), (2, 0, 1)) == (2, 0, None)
    assert relabelled_supplier((None,), (0,)) == (None,)


def test_a_relabelled_network_holds_the_same_games_under_new_labels() -> None:
    labels = (3, 0, 4, 1, 2)

    renamed = LABELLED_TREE.relabelled(labels)

    assert renamed.supplier == relabelled_supplier(LABELLED_TREE.supplier, labels)
    assert sorted(node_levels(renamed.supplier)) == sorted(
        node_levels(LABELLED_TREE.supplier)
    )
    for node, label in enumerate(labels):
        assert renamed.nodes[label] == LABELLED_TREE.nodes[node]
        assert renamed.population_weight[label] == LABELLED_TREE.population_weight[node]
    inverse = sorted(range(len(labels)), key=lambda node: labels[node])
    assert renamed.relabelled(inverse) == LABELLED_TREE


def test_network_batches_group_named_networks_with_one_key() -> None:
    for group in NETWORK_BATCHES:
        assert len(group) > 1
        assert len({network_key(instance) for instance in group}) == 1
    # A group of two also fills a matrix of scenarios, and one of three
    # does not.
    assert {len(group) for group in NETWORK_BATCHES} == {2, 3}


@pytest.mark.parametrize(
    "build", [batched_network_problem, batched_ergodic_network_problem]
)
def test_batched_network_problem_holds_one_scenario_per_instance(build: Any) -> None:
    group = NETWORK_BATCHES[0]

    flat = build(group)
    column = build(group, (len(group), 1))
    single = build(group[:1], ())

    assert flat.batch_shape == (len(group),)
    assert column.batch_shape == (len(group), 1)
    assert single.batch_shape == ()
    for index, instance in enumerate(group):
        alone = build([instance], ())
        for name, tensor in alone.state_dict().items():
            batched, matrix = flat.state_dict()[name], column.state_dict()[name]
            if batched.shape == tensor.shape:
                # The edges of the network and a default terminal cost are
                # shared by the scenarios.
                assert torch.equal(batched, tensor), name
                continue
            assert torch.equal(batched[index], tensor), name
            assert torch.equal(matrix[index, 0], tensor), name


def test_batched_network_problem_fills_two_batch_dimensions_in_row_major_order() -> (
    None
):
    first, second = NETWORK_BATCHES[1]
    group = (first, second, second, first)

    problem = batched_network_problem(group, (2, 2))

    assert problem.batch_shape == (2, 2)
    for index, instance in enumerate(group):
        weights = problem.population_weight[divmod(index, 2)]
        assert weights.tolist() == list(instance.population_weight)


@pytest.mark.parametrize(
    "other",
    [
        replace(SERIAL_CHAIN, supplier=(None, 0, 0)),
        replace(SERIAL_CHAIN, rationing=False),
        replace(
            SERIAL_CHAIN,
            nodes=tuple(replace(node, steps=5) for node in SERIAL_CHAIN.nodes),
        ),
    ],
    ids=["supplier", "rationing", "grids"],
)
def test_batched_network_problem_rejects_instances_with_different_keys(
    other: NetworkInstance,
) -> None:
    with pytest.raises(ValueError, match="network key"):
        batched_network_problem([SERIAL_CHAIN, other])


def test_a_network_rejects_nodes_on_different_grids() -> None:
    first, *others = SERIAL_CHAIN.nodes
    mixed = replace(SERIAL_CHAIN, nodes=(replace(first, size=31), *others))

    with pytest.raises(ValueError, match="batch key"):
        mixed.problem()
