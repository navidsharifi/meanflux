"""Tests for `tests/instances.py`, the named games shared by the tests."""

from dataclasses import replace

import pytest
import torch

from meanflux import LinearQuadraticHamiltonian, MeanTargetCouplingCost
from meanflux.numerics import midpoint
from tests.instances import (
    BATCHES,
    INSTANCES,
    MEAN_TARGET,
    MEAN_TARGET_GAME,
    Instance,
    batch_key,
    batched_problem,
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
