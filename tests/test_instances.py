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
    SATURATING_TARGET_GAME,
    Instance,
    SaturatingTargetCouplingCost,
    batch_key,
    batched_problem,
    newsvendor_problem,
    saturating_target_problem,
    with_density_guess,
)
from tests.oracles import (
    ergodic_linear_quadratic_equilibrium,
    gaussian_density,
    linear_quadratic_equilibrium,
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
