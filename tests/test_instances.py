"""Tests for `tests/instances.py`, the named games shared by the tests."""

import inspect
from dataclasses import replace

import pytest
import torch

from meanflux import (
    LinearQuadraticHamiltonian,
    LocalCouplingCost,
    MeanTargetCouplingCost,
    OrderRateHamiltonian,
)
from meanflux.numerics import midpoint
from tests.instances import (
    BATCHES,
    CONGESTION,
    ERGODIC_MEAN_TARGET_GAME,
    INSTANCES,
    MEAN_TARGET,
    MEAN_TARGET_GAME,
    NEWSVENDOR_NODES,
    Instance,
    batch_key,
    batched_problem,
    newsvendor_problem,
)
from tests.oracles import (
    ergodic_linear_quadratic_equilibrium,
    linear_quadratic_equilibrium,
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
