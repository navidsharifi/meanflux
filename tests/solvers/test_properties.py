"""Properties that every solver of a finite-horizon game satisfies.

Each property is a Hypothesis test over games drawn from both Hamiltonians,
with and without a coupling, on small grids, and it replays every named
instance of `tests/instances.py` as an explicit example (lesson L30). The
solvers run a fixed number of iterations, since the properties hold for
every iterate of the scheme, converged or not: the density keeps its mass
and its sign, the value is monotone in the terminal cost and shifts with a
constant added to it, and a batched solve equals the looped solves. From
any guess of the density the density keeps its mass and its sign too, and
it starts at the initial density. A new solver of a `FiniteHorizonProblem`
of independent nodes joins `SOLVERS`.
`GaussSeidelSolver` needs a network, and `test_gauss_seidel.py` checks the
same properties on networks. `ContinuationSolver` needs a batch dimension
and solves its points one from another, so `test_continuation.py` checks it
against a loop over the points.
"""

from dataclasses import replace
from typing import Any

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from meanflux import FiniteHorizonResult, FixedPointSolver, NewtonSolver
from meanflux.core import Solver
from meanflux.numerics import midpoint
from tests.instances import (
    BATCHES,
    INSTANCES,
    Instance,
    batch_key,
    batched_problem,
    with_density_guess,
)
from tests.strategies import EXAMPLES, batches, instances, replay
from tests.tolerances import rounding_tolerance

SOLVERS: dict[str, Solver[Any, FiniteHorizonResult]] = {
    "FixedPointSolver": FixedPointSolver(
        relaxation=0.5, max_iter=2, tol=1e-300, newton_iterations=8
    ),
    # Chunks of two scenarios, so a batch of three ends in a partial chunk.
    "FixedPointSolver-chunks": FixedPointSolver(
        relaxation=0.5, max_iter=2, tol=1e-300, newton_iterations=8, chunk_size=2
    ),
    # Three iterations, so two relaxations come from Aitken's rule.
    "FixedPointSolver-aitken": FixedPointSolver(
        acceleration="aitken", max_iter=3, tol=1e-300, newton_iterations=8
    ),
    # Two GMRES iterations, so the Newton steps are inexact and the line
    # search has steps to shorten.
    "NewtonSolver": NewtonSolver(
        max_iter=2, tol=1e-300, gmres_iterations=2, newton_iterations=8
    ),
    "NewtonSolver-chunks": NewtonSolver(
        max_iter=2, tol=1e-300, gmres_iterations=2, newton_iterations=8, chunk_size=2
    ),
}
"""Every finite-horizon solver, with a fixed number of iterations, by name."""

with_every_solver = pytest.mark.parametrize(
    "solver", SOLVERS.values(), ids=SOLVERS.keys()
)


def terminal_cost(instance: Instance, seed: int, scale: float) -> torch.Tensor:
    """Return a random terminal cost on the grid of `instance`."""
    generator = torch.Generator().manual_seed(seed)
    return scale * torch.rand(instance.size, generator=generator, dtype=torch.float64)


def density_guess(instance: Instance, seed: int) -> torch.Tensor:
    """Return random densities of mass one, shape `(1, Nt + 1, Nx)`."""
    generator = torch.Generator().manual_seed(seed)
    density = torch.rand(
        (1, instance.steps + 1, instance.size), generator=generator, dtype=torch.float64
    )
    mass = midpoint(density, spacing=instance.grid.spacing)
    return density / mass.unsqueeze(-1)


# Mass and sign.


@with_every_solver
@given(instance=instances())
@settings(max_examples=EXAMPLES)
@replay("instance", INSTANCES)
def test_density_keeps_its_mass_and_sign_at_every_time(
    solver: Solver[Any, FiniteHorizonResult], instance: Instance
) -> None:
    result = solver.solve(instance.problem())

    mass = midpoint(result.density, spacing=instance.grid.spacing)
    torch.testing.assert_close(
        mass,
        torch.ones_like(mass),
        rtol=0.0,
        atol=rounding_tolerance(torch.float64),
    )
    assert bool((result.density >= 0).all())


@with_every_solver
@given(instance=instances(), seed=st.integers(0, 2**31 - 1))
@settings(max_examples=EXAMPLES)
@replay("instance", INSTANCES, seed=0)
def test_density_from_a_guess_keeps_its_mass_its_sign_and_its_start(
    solver: Solver[Any, FiniteHorizonResult], instance: Instance, seed: int
) -> None:
    problem = instance.problem()
    guess = density_guess(instance, seed)

    result = solver.solve(with_density_guess(problem, guess))

    mass = midpoint(result.density, spacing=instance.grid.spacing)
    torch.testing.assert_close(
        mass,
        torch.ones_like(mass),
        rtol=0.0,
        atol=rounding_tolerance(torch.float64),
    )
    assert bool((result.density >= 0).all())
    start = result.density[..., 0, :]
    assert torch.equal(start, problem.initial_density.expand_as(start))


@with_every_solver
@given(instance=instances(hamiltonian="order_rate"))
@settings(max_examples=EXAMPLES)
@replay("instance", [item for item in INSTANCES if item.hamiltonian == "order_rate"])
def test_order_rate_of_the_order_rate_hamiltonian_is_nonnegative(
    solver: Solver[Any, FiniteHorizonResult], instance: Instance
) -> None:
    result = solver.solve(instance.problem())

    assert bool((result.order_rate >= 0).all())


# Monotonicity and translation in the terminal cost.


@with_every_solver
@given(
    instance=instances(),
    seed=st.integers(0, 2**31 - 1),
    gap=st.floats(0.0, 3.0),
)
@settings(max_examples=EXAMPLES)
@replay("instance", INSTANCES, seed=0, gap=1.0)
def test_value_of_a_control_problem_is_monotone_in_the_terminal_cost(
    solver: Solver[Any, FiniteHorizonResult],
    instance: Instance,
    seed: int,
    gap: float,
) -> None:
    # Without coupling the HJB equation does not read the density, and the
    # monotone scheme keeps the order of the terminal costs.
    instance = replace(instance, coupling=None)
    lower = terminal_cost(instance, seed, 2.0)
    upper = lower + terminal_cost(instance, seed + 1, gap)

    below = solver.solve(instance.problem(terminal_cost=lower)).value
    above = solver.solve(instance.problem(terminal_cost=upper)).value

    scale = 1.0 + float(above.abs().max())
    assert float((below - above).max()) <= rounding_tolerance(torch.float64) * scale


@with_every_solver
@given(
    instance=instances(),
    seed=st.integers(0, 2**31 - 1),
    shift=st.floats(-10.0, 10.0),
)
@settings(max_examples=EXAMPLES)
@replay("instance", INSTANCES, seed=0, shift=5.0)
def test_a_constant_in_the_terminal_cost_shifts_the_value_only(
    solver: Solver[Any, FiniteHorizonResult],
    instance: Instance,
    seed: int,
    shift: float,
) -> None:
    cost = terminal_cost(instance, seed, 2.0)

    plain = solver.solve(instance.problem(terminal_cost=cost))
    shifted = solver.solve(instance.problem(terminal_cost=cost + shift))

    # The scheme reads the value through differences only, which lose the
    # digits of the shift relative to the grid spacing.
    tolerance = (
        rounding_tolerance(torch.float64)
        * (1.0 + abs(shift) + float(plain.value.abs().max()))
        / instance.grid.spacing
    )
    torch.testing.assert_close(
        shifted.value - shift, plain.value, rtol=0.0, atol=tolerance
    )
    torch.testing.assert_close(shifted.density, plain.density, rtol=0.0, atol=tolerance)


# Batching.


@with_every_solver
@given(group=batches())
@settings(max_examples=EXAMPLES)
@replay("group", BATCHES)
def test_batched_solve_equals_looped_solves(
    solver: Solver[Any, FiniteHorizonResult], group: tuple[Instance, ...]
) -> None:
    assert len({batch_key(item) for item in group}) == 1

    batched = solver.solve(batched_problem(group))

    for index, instance in enumerate(group):
        alone = solver.solve(instance.problem())
        for name in ("value", "density", "order_rate"):
            expected = getattr(alone, name)
            scale = 1.0 + float(expected.abs().max())
            torch.testing.assert_close(
                getattr(batched, name)[index],
                expected,
                rtol=0.0,
                atol=rounding_tolerance(torch.float64) * scale,
            )
        assert int(batched.status.num_iterations[index]) == int(
            alone.status.num_iterations
        )
