"""Tests for `meanflux.solvers.fixed_point`.

The reference is the Gaussian equilibrium of the mean-target
linear-quadratic game in `tests/oracles.py`. Most tests use a coarse grid
and few time steps, since every iteration is a sweep of the time grid.
"""

import functools
import math
from dataclasses import replace
from typing import Any

import pytest
import torch
from hypothesis import given, settings
from torch import nn
from torch.autograd import gradcheck, gradgradcheck

from meanflux import (
    FiniteHorizonProblem,
    FixedPointSolver,
    Grid,
    LinearQuadraticHamiltonian,
    MeanTargetCouplingCost,
    OrderRateHamiltonian,
    SupplyNetwork,
    TimeGrid,
)
from meanflux.core import ConvergenceStatus
from meanflux.numerics import (
    fokker_planck_step,
    hjb_step,
    midpoint,
    one_sided_differences,
)
from tests.fixture_types import HostSyncCounter, OperationCounter
from tests.instances import (
    COARSE_TIME_CONGESTION,
    CONGESTION,
    INSTANCES,
    MEAN_TARGET_GAME,
    UPPER_END,
    Instance,
    batched_problem,
    with_density_guess,
)
from tests.oracles import linear_quadratic_equilibrium
from tests.strategies import EXAMPLES, instances, replay
from tests.tolerances import rounding_tolerance
from tools.cuda_graphs import GraphSpy, as_if_captured, capture
from tools.operations import MemoryRecorder

GAME = MEAN_TARGET_GAME

GRID = Grid(lower=-6.0, upper=8.0, size=57)
TIME_GRID = TimeGrid(horizon=1.0, steps=10)

# Tensor operations of one iteration on the uncoupled problem of
# `uncoupled_problem`, pinned (see `test_operation_count_per_iteration_is_fixed`).
OPERATIONS_PER_ITERATION = 1734

# A solve with a fixed number of iterations: the flags are never read.
UNROLLED: dict[str, Any] = {"max_iter": 2, "tol": 1e-300, "check_interval": 5}


def initial_density(
    grid: Grid = GRID, dtype: torch.dtype = torch.float64, device: str = "cpu"
) -> torch.Tensor:
    """Return the normal initial density of `GAME`, of mass one on `grid`."""
    points = grid.points(dtype=torch.float64)
    density = torch.exp(
        -0.5 * (points - GAME["initial_mean"]) ** 2 / GAME["initial_variance"]
    )
    density = density / midpoint(density, spacing=grid.spacing)
    return density.to(dtype=dtype, device=device)


def game_problem(
    *,
    grid: Grid = GRID,
    time_grid: TimeGrid = TIME_GRID,
    dtype: torch.dtype = torch.float64,
    device: str = "cpu",
    coupled: bool = True,
    terminal_cost: torch.Tensor | None = None,
    **changes: Any,
) -> FiniteHorizonProblem:
    """Return the mean-target game, with tensors or numbers from `changes`."""
    game = {**GAME, **changes}
    options: dict[str, Any] = {"dtype": dtype, "device": device}
    return FiniteHorizonProblem(
        hamiltonian=LinearQuadraticHamiltonian(
            game["ordering_cost"], game["deviation_cost"], game["target"], **options
        ),
        grid=grid,
        time_grid=time_grid,
        demand=game["demand"],
        volatility=game["volatility"],
        initial_density=initial_density(grid, dtype, device),
        terminal_cost=terminal_cost,
        coupling_cost=(
            MeanTargetCouplingCost(
                game["coupling_deviation_cost"], game["mean_weight"], **options
            )
            if coupled
            else None
        ),
    )


def uncoupled_problem(device: str = "cpu") -> FiniteHorizonProblem:
    """Return a control problem, solved exactly by one sweep each way."""
    return game_problem(
        time_grid=TimeGrid(horizon=0.5, steps=3), coupled=False, device=device
    )


# Agreement with the closed form.


def errors(size: int, steps: int) -> tuple[float, ...]:
    """Solve the game and return the errors against the closed form."""
    grid = Grid(lower=-6.0, upper=8.0, size=size)
    solution = linear_quadratic_equilibrium(horizon=1.0, steps=steps, **GAME)
    result = FixedPointSolver(tol=1e-10).solve(
        game_problem(grid=grid, time_grid=TimeGrid(horizon=1.0, steps=steps))
    )
    assert bool(result.status.converged)
    found = solution.errors(
        result.value[0],
        result.density[0],
        result.order_rate[0],
        points=grid.points(dtype=torch.float64),
        spacing=grid.spacing,
        ordering_cost=GAME["ordering_cost"],
    )
    return tuple(found.values())


def test_solution_converges_to_the_closed_form_at_first_order() -> None:
    coarse = errors(141, 25)
    fine = errors(281, 50)

    assert fine[0] < 0.05
    assert fine[2] < 8e-3
    assert fine[3] < 0.02
    for before, after in zip(coarse, fine, strict=True):
        assert 1.7 < before / after < 2.3


@pytest.mark.parametrize("coupling", ["mean_target", "local"])
def test_returned_pair_solves_the_discrete_system(coupling: str) -> None:
    # The local coupling of `CONGESTION` converges faster with damping.
    if coupling == "mean_target":
        problem, solver = game_problem(), FixedPointSolver(tol=1e-11)
    else:
        problem = CONGESTION.problem()
        solver = FixedPointSolver(relaxation=0.5, tol=1e-11, max_iter=100)
    grid = problem.grid
    result = solver.solve(problem)
    value, density = result.value[0], result.density[0]
    coupling_cost = problem.coupling_cost
    assert coupling_cost is not None
    options: dict[str, Any] = {
        "hamiltonian": problem.hamiltonian,
        "demand": problem.demand,
        "diffusion": 0.5 * problem.volatility**2,
        "step_size": problem.time_grid.step_size,
        "spacing": grid.spacing,
    }

    assert bool(result.status.converged)
    step = problem.time_grid.step_size
    for index in range(problem.time_grid.steps):
        # Achdou and Capuzzo-Dolcetta pair u^n with the coupling at m^(n+1).
        cost = problem.hamiltonian.running_cost(grid) + coupling_cost(
            density[index + 1][None], grid=grid
        )
        earlier = hjb_step(value[index + 1][None], cost, newton_iterations=8, **options)
        later = fokker_planck_step(density[index][None], value[index][None], **options)
        torch.testing.assert_close(
            earlier[0], value[index], rtol=0.0, atol=2e-11 * step
        )
        torch.testing.assert_close(
            later[0], density[index + 1], rtol=0.0, atol=2e-11 * step
        )


@given(instance=instances())
@settings(max_examples=EXAMPLES)
@replay("instance", INSTANCES)
def test_a_game_without_coupling_is_solved_by_the_first_iteration(
    instance: Instance,
) -> None:
    # The HJB equation does not read the density, so the first backward and
    # forward sweeps solve the discrete system.
    problem = replace(instance, coupling=None).problem()

    status = FixedPointSolver(tol=1e-9, newton_iterations=8).solve(problem).status

    assert bool(status.converged)
    assert int(status.num_iterations) == 1


@pytest.mark.parametrize("mean_weight", [-1.0, 1.0])
def test_monotone_and_herding_couplings_converge(mean_weight: float) -> None:
    status = (
        FixedPointSolver(tol=1e-10).solve(game_problem(mean_weight=mean_weight)).status
    )

    assert bool(status.converged)
    assert float(status.residual) < 1e-10


def test_relaxation_converges_where_the_plain_iteration_diverges() -> None:
    # A strongly monotone coupling makes the plain iteration overshoot.
    problem = game_problem(time_grid=TimeGrid(horizon=2.0, steps=10), mean_weight=-2.0)

    plain = FixedPointSolver(max_iter=40, newton_iterations=8).solve(problem).status
    damped = (
        FixedPointSolver(relaxation=0.5, max_iter=40, tol=1e-10, newton_iterations=8)
        .solve(problem)
        .status
    )

    assert not bool(plain.converged)
    assert float(plain.residual) > 1.0
    assert bool(damped.converged)


# The game with a local coupling, which has no closed form.


def test_local_coupling_of_zero_cost_gives_the_uncoupled_solve() -> None:
    coupled = FixedPointSolver(tol=1e-11).solve(
        replace(CONGESTION, coupling=0.0).problem()
    )
    uncoupled = FixedPointSolver(tol=1e-11).solve(
        replace(CONGESTION, coupling=None).problem()
    )

    for field in ("value", "density", "order_rate"):
        torch.testing.assert_close(
            getattr(coupled, field), getattr(uncoupled, field), rtol=0.0, atol=1e-12
        )


def test_congestion_equilibrium_does_not_depend_on_the_relaxation() -> None:
    # The coupling is strictly monotone, so the discrete system has one
    # solution, whichever path the iteration takes to it.
    problem = replace(CONGESTION, coupling=0.5).problem()

    plain = FixedPointSolver(tol=1e-11, max_iter=100).solve(problem)
    damped = FixedPointSolver(relaxation=0.5, tol=1e-11, max_iter=100).solve(problem)

    assert bool(plain.status.converged)
    assert bool(damped.status.converged)
    assert int(plain.status.num_iterations) != int(damped.status.num_iterations)
    for field in ("value", "density", "order_rate"):
        torch.testing.assert_close(
            getattr(plain, field), getattr(damped, field), rtol=0.0, atol=1e-9
        )


def test_congestion_spreads_the_density_of_the_firms() -> None:
    # Measured, not a theorem: a larger cost of crowding lowers the peak of
    # the density at the horizon and widens it.
    costs = [0.0, 0.5, 2.0]
    problem = batched_problem([replace(CONGESTION, coupling=cost) for cost in costs])
    points = problem.grid.points(dtype=torch.float64)
    spacing = problem.grid.spacing

    density = (
        FixedPointSolver(relaxation=0.5, tol=1e-10, max_iter=200)
        .solve(problem)
        .density[:, 0, -1]
    )

    mean = midpoint(points * density, spacing=spacing)
    variance = midpoint((points - mean[:, None]) ** 2 * density, spacing=spacing)
    peak = density.amax(dim=-1)
    assert bool((peak.diff() < 0).all())
    assert bool((variance.diff() > 0).all())


@pytest.mark.slow
def test_congestion_game_converges_at_first_order_under_refinement() -> None:
    # Without a closed form, successive differences on grids refined by two
    # in space and time must halve. The value and the order rate at time
    # zero are compared in the bulk, away from the boundary layer of the
    # reflecting ends, and the density at the horizon everywhere. Grids
    # coarser than 41 points are not yet in the asymptotic range (D172).
    solver = FixedPointSolver(relaxation=0.5, tol=1e-11, max_iter=100)
    levels = [replace(CONGESTION, size=40 * 2**k + 1, steps=8 * 2**k) for k in range(3)]
    results = [solver.solve(level.problem()) for level in levels]

    def gap(field: str, time: int, coarse: int) -> float:
        here = getattr(results[coarse], field)[0, time]
        difference = here - getattr(results[coarse + 1], field)[0, time, ::2]
        if field == "density":
            return float(difference.abs().max())
        points = levels[coarse].grid.points(dtype=torch.float64)
        return float(difference[(points > -3.0) & (points < 6.0)].abs().max())

    for field, time in (("value", 0), ("order_rate", 0), ("density", -1)):
        ratio = gap(field, time, 0) / gap(field, time, 1)
        assert 1.5 < ratio < 2.5, (field, ratio)


def test_relaxation_solves_a_strong_congestion() -> None:
    # The plain iteration oscillates, as on the finer grid of `crowd_averse`.
    problem = replace(CONGESTION, coupling=8.0, size=21, steps=4).problem()

    plain = FixedPointSolver(max_iter=40).solve(problem).status
    damped = (
        FixedPointSolver(relaxation=0.5, max_iter=60, tol=1e-10).solve(problem).status
    )

    assert not bool(plain.converged)
    assert float(plain.residual) > 1.0
    assert bool(damped.converged)


def test_more_newton_iterations_resolve_the_hjb_residual_on_large_time_steps(
    device: torch.device,
) -> None:
    problem = COARSE_TIME_CONGESTION.problem(device=str(device))

    def solve(count: int) -> ConvergenceStatus:
        solver = FixedPointSolver(
            relaxation=0.5, max_iter=40, tol=1e-8, newton_iterations=count
        )
        return solver.solve(problem).status

    four = solve(4)
    six = solve(6)

    assert not bool(four.converged)
    assert int(four.num_iterations) == 40
    assert 1e-6 < float(four.residual) < 1e-5
    assert bool(six.converged)
    assert float(six.residual) <= 1e-8


def test_residual_detects_an_unconverged_newton_iteration() -> None:
    # One Newton iteration leaves an error in every HJB step, which the
    # residual of the discrete system sees.
    status = (
        FixedPointSolver(max_iter=30, tol=1e-10, newton_iterations=1)
        .solve(game_problem(time_grid=TimeGrid(horizon=2.0, steps=10)))
        .status
    )

    assert not bool(status.converged)
    assert float(status.residual) > 1e-6


# Paths in time and several nodes.

# The residual of these games stops falling near 1e-12, its rounding floor.
PATH_SOLVER = FixedPointSolver(tol=1e-10, max_iter=100)


def path_problem(**changes: Any) -> FiniteHorizonProblem:
    """Return the coupled mean-target game, with arguments replaced by `changes`."""
    options: dict[str, Any] = {"dtype": torch.float64}
    arguments: dict[str, Any] = {
        "hamiltonian": LinearQuadraticHamiltonian(
            GAME["ordering_cost"], GAME["deviation_cost"], GAME["target"], **options
        ),
        "grid": GRID,
        "time_grid": TIME_GRID,
        "demand": GAME["demand"],
        "volatility": GAME["volatility"],
        "initial_density": initial_density(),
        "coupling_cost": MeanTargetCouplingCost(
            GAME["coupling_deviation_cost"], GAME["mean_weight"], **options
        ),
    }
    arguments.update(changes)
    return FiniteHorizonProblem(**arguments)


def demand_path() -> torch.Tensor:
    """Return a seasonal demand of one node, shape `(1, Nt + 1)`."""
    times = TIME_GRID.times(dtype=torch.float64)
    demand: torch.Tensor = 0.3 * torch.sin(2.0 * math.pi * times) + GAME["demand"]
    return demand.unsqueeze(0)


def fill_path() -> torch.Tensor:
    """Return a fill factor of one node that falls from 0.9 to 0.6."""
    return torch.linspace(0.9, 0.6, TIME_GRID.size, dtype=torch.float64).unsqueeze(0)


def test_a_constant_path_equals_its_single_value() -> None:
    size = TIME_GRID.size
    constant = PATH_SOLVER.solve(
        path_problem(
            demand=torch.full((1, 1), 0.5, dtype=torch.float64), fill_factor=0.8
        )
    )
    path = PATH_SOLVER.solve(
        path_problem(
            demand=torch.full((1, size), 0.5, dtype=torch.float64),
            fill_factor=torch.full((1, size), 0.8, dtype=torch.float64),
        )
    )

    for name in ("value", "density", "order_rate"):
        assert torch.equal(getattr(path, name), getattr(constant, name)), name


def test_the_last_point_of_the_demand_is_not_used() -> None:
    demand = demand_path()
    changed = demand.clone()
    changed[..., -1] = 5.0

    expected = PATH_SOLVER.solve(path_problem(demand=demand))
    found = PATH_SOLVER.solve(path_problem(demand=changed))

    for name in ("value", "density", "order_rate"):
        assert torch.equal(getattr(found, name), getattr(expected, name)), name


def test_the_last_point_of_the_fill_factor_sets_only_the_last_order_rate() -> None:
    fill = fill_path()
    changed = fill.clone()
    changed[..., -1] = 0.3

    expected = PATH_SOLVER.solve(path_problem(fill_factor=fill))
    found = PATH_SOLVER.solve(path_problem(fill_factor=changed))

    assert torch.equal(found.value, expected.value)
    assert torch.equal(found.density, expected.density)
    assert torch.equal(found.order_rate[..., :-1, :], expected.order_rate[..., :-1, :])
    # The order rate of the linear-quadratic Hamiltonian is proportional to
    # the fill factor.
    torch.testing.assert_close(
        found.order_rate[..., -1, :], expected.order_rate[..., -1, :] * 0.3 / 0.6
    )


def test_returned_pair_solves_the_discrete_system_with_paths_in_time() -> None:
    demand, fill = demand_path(), fill_path()
    problem = path_problem(demand=demand, fill_factor=fill)
    grid, step = problem.grid, problem.time_grid.step_size
    coupling_cost = problem.coupling_cost
    assert coupling_cost is not None
    result = PATH_SOLVER.solve(problem)
    value, density = result.value[0], result.density[0]

    assert bool(result.status.converged)
    for index in range(problem.time_grid.steps):
        options: dict[str, Any] = {
            "hamiltonian": problem.hamiltonian,
            "demand": demand[:, index],
            "fill_factor": fill[:, index],
            "diffusion": 0.5 * problem.volatility**2,
            "step_size": step,
            "spacing": grid.spacing,
        }
        cost = problem.hamiltonian.running_cost(grid) + coupling_cost(
            density[index + 1][None], grid=grid
        )
        earlier = hjb_step(value[index + 1][None], cost, newton_iterations=8, **options)
        later = fokker_planck_step(density[index][None], value[index][None], **options)
        torch.testing.assert_close(
            earlier[0], value[index], rtol=0.0, atol=2e-10 * step
        )
        torch.testing.assert_close(
            later[0], density[index + 1], rtol=0.0, atol=2e-10 * step
        )
    forward, backward = one_sided_differences(value, spacing=grid.spacing)
    order_rate = problem.hamiltonian.order_rate(0.5 * (forward + backward), fill[0])
    torch.testing.assert_close(result.order_rate[0], order_rate, rtol=0.0, atol=0.0)


def test_a_fill_factor_acts_as_a_higher_ordering_cost() -> None:
    # The Hamiltonian depends on the fill factor and the ordering cost only
    # through phi^2 / c, and the order rate phi p / c is 1 / phi times the
    # order rate without rationing.
    fill = 0.8
    hamiltonian = LinearQuadraticHamiltonian(
        GAME["ordering_cost"] / fill**2,
        GAME["deviation_cost"],
        GAME["target"],
        dtype=torch.float64,
    )

    rationed = PATH_SOLVER.solve(path_problem(fill_factor=fill))
    equivalent = PATH_SOLVER.solve(path_problem(hamiltonian=hamiltonian))

    tolerance: dict[str, Any] = {"rtol": 0.0, "atol": 1e-11}
    torch.testing.assert_close(rationed.value, equivalent.value, **tolerance)
    torch.testing.assert_close(rationed.density, equivalent.density, **tolerance)
    torch.testing.assert_close(
        rationed.order_rate, equivalent.order_rate / fill, **tolerance
    )


def test_independent_nodes_equal_separate_solves() -> None:
    # Three nodes with their own demand path, fill factor and volatility. An
    # unrolled solve runs the same iterations for every node.
    times = TIME_GRID.times(dtype=torch.float64)
    demand = torch.stack([0.3 + 0.2 * times, 0.5 + 0 * times, 0.7 - 0.2 * times])
    fill = torch.tensor([[1.0], [0.8], [0.6]], dtype=torch.float64)
    volatility = torch.tensor([0.4, 0.6, 0.8], dtype=torch.float64)
    solver = FixedPointSolver(**UNROLLED)

    joint = solver.solve(
        path_problem(
            demand=demand,
            fill_factor=fill,
            volatility=volatility,
            initial_density=initial_density().expand(3, -1),
        )
    )

    assert joint.value.shape == (3, TIME_GRID.size, GRID.size)
    for node in range(3):
        alone = solver.solve(
            path_problem(
                demand=demand[node : node + 1],
                fill_factor=fill[node : node + 1],
                volatility=volatility[node : node + 1],
            )
        )
        for name in ("value", "density", "order_rate"):
            torch.testing.assert_close(
                getattr(joint, name)[node],
                getattr(alone, name)[0],
                rtol=rounding_tolerance(torch.float64),
                atol=rounding_tolerance(torch.float64),
                msg=f"{name} of node {node}",
            )


def test_batched_paths_equal_looped_solves() -> None:
    demand = torch.stack([demand_path(), 0.5 * demand_path()])
    fill = torch.stack(
        [fill_path(), torch.ones(1, TIME_GRID.size, dtype=torch.float64)]
    )
    solver = FixedPointSolver(**UNROLLED)

    batched = solver.solve(path_problem(demand=demand, fill_factor=fill))

    assert batched.value.shape == (2, 1, TIME_GRID.size, GRID.size)
    for index in range(2):
        alone = solver.solve(
            path_problem(demand=demand[index], fill_factor=fill[index])
        )
        for name in ("value", "density", "order_rate"):
            torch.testing.assert_close(
                getattr(batched, name)[index],
                getattr(alone, name),
                rtol=rounding_tolerance(torch.float64),
                atol=rounding_tolerance(torch.float64),
                msg=name,
            )


def test_a_problem_with_a_network_is_rejected() -> None:
    problem = path_problem(
        network=SupplyNetwork([None, 0]),
        initial_density=initial_density().expand(2, -1),
    )

    with pytest.raises(ValueError, match="FixedPointSolver solves independent nodes"):
        FixedPointSolver().solve(problem)


# Invariants.


def test_density_keeps_its_mass_and_sign_at_every_time() -> None:
    result = FixedPointSolver(tol=1e-10).solve(game_problem(mean_weight=-1.0))

    mass = midpoint(result.density, spacing=GRID.spacing)
    torch.testing.assert_close(
        mass, torch.ones_like(mass), rtol=0.0, atol=rounding_tolerance(torch.float64)
    )
    assert bool((result.density >= 0).all())


def test_result_starts_at_the_initial_density_and_ends_at_the_terminal_cost() -> None:
    terminal = 0.1 * GRID.points(dtype=torch.float64) ** 2
    result = FixedPointSolver(tol=1e-10).solve(game_problem(terminal_cost=terminal))

    assert torch.equal(result.density[0, 0], initial_density())
    assert torch.equal(result.value[0, -1], terminal)


def test_order_rate_is_that_of_the_central_difference() -> None:
    problem = game_problem()
    result = FixedPointSolver(tol=1e-10).solve(problem)
    value = result.value[0]
    central = torch.empty_like(value)
    central[:, 1:-1] = (value[:, 2:] - value[:, :-2]) / (2 * GRID.spacing)
    central[:, 0] = (value[:, 1] - value[:, 0]) / (2 * GRID.spacing)
    central[:, -1] = (value[:, -1] - value[:, -2]) / (2 * GRID.spacing)

    torch.testing.assert_close(
        result.order_rate[0], -central / GAME["ordering_cost"], rtol=1e-12, atol=1e-12
    )


# Batches, options, devices and dtypes.


def test_batched_solve_equals_looped_solves() -> None:
    weights = torch.tensor([[-1.0], [0.0], [1.0]], dtype=torch.float64)
    batched = FixedPointSolver(tol=1e-10).solve(game_problem(mean_weight=weights))

    assert batched.value.shape == (3, 1, 11, GRID.size)
    counts = set()
    for scenario in range(3):
        single = FixedPointSolver(tol=1e-10).solve(
            game_problem(mean_weight=float(weights[scenario]))
        )
        for name in ("value", "density", "order_rate"):
            torch.testing.assert_close(
                getattr(batched, name)[scenario],
                getattr(single, name),
                rtol=0.0,
                atol=rounding_tolerance(torch.float64),
            )
        assert batched.status.num_iterations[scenario] == single.status.num_iterations
        counts.add(int(single.status.num_iterations))
    # The scenarios converge at different iterations, so freezing is tested.
    assert len(counts) > 1


def test_result_does_not_depend_on_check_interval() -> None:
    weights = torch.tensor([[-1.0], [1.0]], dtype=torch.float64)
    problem = game_problem(mean_weight=weights)

    every = FixedPointSolver(tol=1e-10, check_interval=1).solve(problem)
    rarely = FixedPointSolver(tol=1e-10, check_interval=7).solve(problem)

    for name in ("value", "density", "order_rate"):
        assert torch.equal(getattr(every, name), getattr(rarely, name))
    assert torch.equal(every.status.num_iterations, rarely.status.num_iterations)


# Chunks of the batch.


def mixed_batch_problem() -> FiniteHorizonProblem:
    """Return the game with a batch (2, 3) broadcast from three modules.

    The demand has the batch shape (2, 1), the target of the Hamiltonian
    (3,) and the mean weight of the coupling cost (2, 3), and the initial
    density is shared.
    """
    return game_problem(
        mean_weight=torch.linspace(-1.0, 1.0, 6, dtype=torch.float64).reshape(2, 3, 1),
        target=torch.tensor([[1.5], [2.0], [2.5]], dtype=torch.float64),
        demand=torch.tensor([0.4, 0.6], dtype=torch.float64).reshape(2, 1, 1, 1),
    )


@pytest.mark.parametrize("chunk_size", [1, 4, 5])
def test_chunked_solve_equals_the_solve_of_the_whole_batch(chunk_size: int) -> None:
    problem = mixed_batch_problem()

    whole = FixedPointSolver(tol=1e-10).solve(problem)
    chunked = FixedPointSolver(tol=1e-10, chunk_size=chunk_size).solve(problem)

    # The tridiagonal solver picks its reduction levels from the number of
    # systems, so the two agree to rounding.
    for name in ("value", "density", "order_rate"):
        expected = getattr(whole, name)
        assert getattr(chunked, name).shape == expected.shape == (2, 3, 1, 11, 57)
        torch.testing.assert_close(
            getattr(chunked, name),
            expected,
            rtol=0.0,
            atol=rounding_tolerance(torch.float64)
            * (1.0 + float(expected.abs().max())),
        )
    assert torch.equal(chunked.status.converged, whole.status.converged)
    assert torch.equal(chunked.status.num_iterations, whole.status.num_iterations)
    assert len(set(whole.status.num_iterations.flatten().tolist())) > 1
    torch.testing.assert_close(
        chunked.status.residual, whole.status.residual, rtol=0.0, atol=1e-12
    )


@pytest.mark.parametrize("chunk_size", [6, 100])
def test_one_chunk_of_the_whole_batch_is_the_solve_of_the_whole_batch(
    chunk_size: int,
) -> None:
    for problem in (mixed_batch_problem(), game_problem()):
        whole = FixedPointSolver(tol=1e-10).solve(problem)
        chunked = FixedPointSolver(tol=1e-10, chunk_size=chunk_size).solve(problem)

        for name in ("value", "density", "order_rate"):
            assert torch.equal(getattr(chunked, name), getattr(whole, name))
        assert torch.equal(chunked.status.residual, whole.status.residual)


def test_a_chunked_solve_leaves_the_problem_unchanged() -> None:
    problem = mixed_batch_problem()
    before = problem.state_dict(keep_vars=True)

    FixedPointSolver(max_iter=2, chunk_size=4).solve(problem)

    after = problem.state_dict(keep_vars=True)
    assert after.keys() == before.keys()
    for name, tensor in before.items():
        assert after[name] is tensor
    assert problem.batch_shape == (2, 3)


def test_vmap_of_a_chunked_solve_equals_the_batched_solve() -> None:
    demands = torch.tensor([0.3, 0.4, 0.5, 0.6], dtype=torch.float64).reshape(4, 1, 1)
    weights = torch.tensor([[-1.0], [1.0]], dtype=torch.float64)

    def solve(weight: torch.Tensor) -> torch.Tensor:
        problem = game_problem(mean_weight=weight, demand=demands)
        density: torch.Tensor = (
            FixedPointSolver(**UNROLLED, chunk_size=3).solve(problem).density
        )
        return density

    mapped = torch.func.vmap(solve)(weights)
    expected = (
        FixedPointSolver(**UNROLLED)
        .solve(game_problem(mean_weight=weights[:, None], demand=demands))
        .density
    )

    assert mapped.shape == expected.shape == (2, 4, 1, 11, 57)
    torch.testing.assert_close(
        mapped, expected, rtol=0.0, atol=rounding_tolerance(torch.float64)
    )


def test_an_unconverged_solve_is_reported_and_returned() -> None:
    result = FixedPointSolver(max_iter=2, tol=1e-10).solve(game_problem())

    assert not bool(result.status.converged)
    assert int(result.status.num_iterations) == 2
    assert float(result.status.residual) > 1e-10
    assert bool(result.density.isfinite().all())


def test_solve_preserves_device_and_dtype(
    device: torch.device, dtype: torch.dtype
) -> None:
    problem = game_problem(dtype=dtype, device=device.type)
    tol = 1e-10 if dtype == torch.float64 else 1e-3

    result = FixedPointSolver(tol=tol).solve(problem)

    assert bool(result.status.converged)
    for tensor in (result.value, result.density, result.order_rate):
        assert tensor.shape == (1, 11, GRID.size)
        assert tensor.device.type == device.type
        assert tensor.dtype == dtype
    assert result.status.residual.device.type == device.type


def test_half_precision_is_solved_in_float32(half_dtype: torch.dtype) -> None:
    half = game_problem().to(half_dtype)
    reference = game_problem().to(half_dtype).float()

    # The residual of a float32 solve stops near eps |u| / dt, about 1e-4.
    result = FixedPointSolver(tol=1e-2).solve(half)
    expected = FixedPointSolver(tol=1e-2).solve(reference)

    # The cell averages of the running cost come back in the dtype of the
    # coefficients and are rounded once. Everything else runs in float32.
    assert result.value.dtype == result.density.dtype == half_dtype
    assert bool(result.status.converged)
    for name in ("value", "density"):
        torch.testing.assert_close(
            getattr(result, name).float(),
            getattr(expected, name),
            rtol=2 * torch.finfo(half_dtype).eps,
            atol=2 * torch.finfo(half_dtype).eps,
        )


# Gradients.


# Costs of the gradient checks. The grid has no point at zero inventory and the
# terminal cost is not symmetric, so no difference of the value is zero: both
# are kinks of the order-rate Hamiltonian, where a finite difference cannot
# match the derivative.
GRADIENT_COSTS = {"linear_quadratic": (1.0, 1.0, 2.0), "order_rate": (1.0, 0.5, 2.0)}


@pytest.mark.parametrize("kind", ["linear_quadratic", "order_rate"])
def test_gradients_of_an_unrolled_solve_are_correct(kind: str) -> None:
    grid = Grid(lower=-2.5, upper=2.5, size=6)
    points = grid.points(dtype=torch.float64)
    density = torch.exp(-0.5 * (points - 0.4) ** 2)
    hamiltonians = {
        "linear_quadratic": LinearQuadraticHamiltonian,
        "order_rate": OrderRateHamiltonian,
    }
    inputs = tuple(
        torch.tensor(value, dtype=torch.float64).requires_grad_()
        for value in (
            *([cost] for cost in GRADIENT_COSTS[kind]),
            [[0.5]],
            [0.6],
            [2.0],
            [0.5],
            (density / midpoint(density, spacing=grid.spacing)).tolist(),
            (0.1 * (points - 0.3) ** 2).tolist(),
        )
    )

    def solve(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
        *costs, demand, volatility, deviation_cost, mean_weight, initial, terminal = (
            tensors
        )
        problem = FiniteHorizonProblem(
            hamiltonian=hamiltonians[kind](*costs),
            grid=grid,
            time_grid=TimeGrid(horizon=0.5, steps=2),
            demand=demand,
            volatility=volatility,
            initial_density=initial,
            terminal_cost=terminal,
            coupling_cost=MeanTargetCouplingCost(deviation_cost, mean_weight),
        )
        # A tolerance no residual reaches unrolls a fixed number of iterations.
        result = FixedPointSolver(max_iter=2, tol=1e-300, newton_iterations=2).solve(
            problem
        )
        return result.value, result.density, result.order_rate

    # Every tensor input of the problem: the costs of the Hamiltonian, the
    # demand, the volatility, the coupling, the initial density and the
    # terminal cost.
    assert gradcheck(solve, inputs)
    assert gradgradcheck(solve, inputs)


def test_gradients_of_a_chunked_solve_are_correct() -> None:
    # Two scenarios in chunks of one, batched in a coefficient of the
    # problem, one of its Hamiltonian and a function on the grid.
    grid = Grid(lower=-2.5, upper=2.5, size=6)
    points = grid.points(dtype=torch.float64)
    density = torch.exp(-0.5 * (points - 0.4) ** 2)
    density = density / midpoint(density, spacing=grid.spacing)
    terminal = 0.1 * (points - 0.3) ** 2 * torch.tensor([[1.0], [2.0]])
    inputs = tuple(
        tensor.to(torch.float64).requires_grad_()
        for tensor in (
            torch.tensor([[1.0], [1.5]]),
            torch.tensor([[[0.4]], [[0.6]]]),
            terminal[:, None],
        )
    )

    def solve(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
        deviation_cost, demand, terminal_cost = tensors
        problem = FiniteHorizonProblem(
            hamiltonian=LinearQuadraticHamiltonian(
                1.0, deviation_cost, 2.0, dtype=torch.float64
            ),
            grid=grid,
            time_grid=TimeGrid(horizon=0.5, steps=2),
            demand=demand,
            volatility=0.6,
            initial_density=density,
            terminal_cost=terminal_cost,
            coupling_cost=MeanTargetCouplingCost(2.0, 0.5, dtype=torch.float64),
        )
        result = FixedPointSolver(
            max_iter=2, tol=1e-300, newton_iterations=2, chunk_size=1
        ).solve(problem)
        return result.value, result.density, result.order_rate

    assert gradcheck(solve, inputs)
    assert gradgradcheck(solve, inputs)


def test_gradient_reaches_a_coefficient_given_as_a_parameter() -> None:
    demand = nn.Parameter(torch.tensor([[0.5]], dtype=torch.float64))
    problem = game_problem(demand=demand)

    result = FixedPointSolver(tol=1e-10).solve(problem)
    result.density[..., -1, :].mul(GRID.points(dtype=torch.float64)).sum().backward()

    assert demand.grad is not None
    assert bool(demand.grad.isfinite().all())


# Starts from a guess of the density.

GUESS_SOLVERS = {
    "plain": FixedPointSolver(tol=1e-10),
    "damped": FixedPointSolver(relaxation=0.5, tol=1e-10),
    "aitken": FixedPointSolver(acceleration="aitken", tol=1e-10),
}
with_every_guess_solver = pytest.mark.parametrize(
    "solver", GUESS_SOLVERS.values(), ids=GUESS_SOLVERS.keys()
)


def nearby_density(**changes: Any) -> torch.Tensor:
    """Return the equilibrium density of the game with another demand."""
    return (
        FixedPointSolver(tol=1e-10).solve(game_problem(demand=0.6, **changes)).density
    )


@with_every_guess_solver
def test_a_solve_from_its_own_density_takes_no_iteration(
    solver: FixedPointSolver,
) -> None:
    problem = game_problem()
    cold = solver.solve(problem)

    warm = solver.solve(with_density_guess(problem, cold.density))

    assert int(cold.status.num_iterations) > 3
    assert int(warm.status.num_iterations) == 0
    assert bool(warm.status.converged)
    # The value of the start is the HJB solution for the guess, the last
    # computation of the solve that returned it.
    for name in ("value", "density", "order_rate"):
        assert torch.equal(getattr(warm, name), getattr(cold, name)), name


@with_every_guess_solver
def test_a_guess_next_to_the_equilibrium_saves_iterations_and_keeps_the_solution(
    solver: FixedPointSolver,
) -> None:
    problem = game_problem()
    cold = solver.solve(problem)

    warm = solver.solve(with_density_guess(problem, nearby_density()))

    assert bool(warm.status.converged)
    assert int(warm.status.num_iterations) < int(cold.status.num_iterations)
    # Both pairs solve the discrete system to 1e-10 per unit of time.
    for name in ("value", "density", "order_rate"):
        torch.testing.assert_close(
            getattr(warm, name), getattr(cold, name), rtol=0.0, atol=1e-9
        )


def test_the_first_time_point_of_a_guess_is_not_read() -> None:
    problem = game_problem()
    guess = nearby_density()
    unread = guess.clone()
    unread[..., 0, :] = math.nan
    solver = FixedPointSolver(relaxation=0.5, max_iter=3, tol=1e-300)

    expected = solver.solve(with_density_guess(problem, guess))
    result = solver.solve(with_density_guess(problem, unread))

    for name in ("value", "density", "order_rate"):
        assert torch.equal(getattr(result, name), getattr(expected, name)), name


@with_every_guess_solver
def test_every_iterate_from_a_guess_starts_at_the_initial_density(
    solver: FixedPointSolver,
) -> None:
    problem = game_problem()
    # A trajectory of densities that is not a solution: the equilibrium
    # backward in time, which starts away from the initial density.
    guess = nearby_density().flip(-2)
    one_iteration = replace_options(solver, max_iter=1, tol=1e-300)

    result = one_iteration.solve(with_density_guess(problem, guess))

    assert torch.equal(result.density[0, 0], problem.initial_density)
    mass = midpoint(result.density, spacing=GRID.spacing)
    torch.testing.assert_close(
        mass, torch.ones_like(mass), rtol=0.0, atol=rounding_tolerance(torch.float64)
    )
    assert bool((result.density >= 0).all())


def replace_options(solver: FixedPointSolver, **options: Any) -> FixedPointSolver:
    """Return a solver with the options of `solver`, some replaced."""
    names = ("relaxation", "acceleration", "max_iter", "tol", "newton_iterations")
    return FixedPointSolver(
        **{**{name: getattr(solver, name) for name in names}, **options}
    )


@functools.cache
def guessed_batch() -> tuple[FiniteHorizonProblem, torch.Tensor]:
    """Return the game for three mean weights and a guess for each of them.

    A problem and a tensor are not written by a solve, so the tests that
    read the same pair share it.
    """
    weights = torch.tensor([[-1.0], [0.0], [1.0]], dtype=torch.float64)
    # The guess of each scenario is the equilibrium of another one.
    guess = nearby_density(mean_weight=weights).flip(0)
    return game_problem(mean_weight=weights), guess


def test_batched_guesses_equal_looped_solves() -> None:
    problem, guess = guessed_batch()
    solver = FixedPointSolver(tol=1e-10)

    batched = solver.solve(with_density_guess(problem, guess))

    for scenario, weight in enumerate((-1.0, 0.0, 1.0)):
        single = solver.solve(
            with_density_guess(game_problem(mean_weight=weight), guess[scenario])
        )
        for name in ("value", "density", "order_rate"):
            torch.testing.assert_close(
                getattr(batched, name)[scenario],
                getattr(single, name),
                rtol=0.0,
                atol=rounding_tolerance(torch.float64),
            )
        assert batched.status.num_iterations[scenario] == single.status.num_iterations


def test_a_guess_shared_by_every_scenario_broadcasts() -> None:
    problem, guess = guessed_batch()
    solver = FixedPointSolver(max_iter=2, tol=1e-300)

    shared = solver.solve(with_density_guess(problem, guess[1]))
    repeated = solver.solve(
        with_density_guess(problem, guess[1].expand(3, -1, -1, -1).clone())
    )

    for name in ("value", "density", "order_rate"):
        assert torch.equal(getattr(shared, name), getattr(repeated, name)), name


@pytest.mark.parametrize("chunk_size", [1, 2])
def test_a_chunked_solve_takes_the_guess_of_each_chunk(chunk_size: int) -> None:
    problem, guess = guessed_batch()
    guessed = with_density_guess(problem, guess)

    whole = FixedPointSolver(tol=1e-10).solve(guessed)
    chunked = FixedPointSolver(tol=1e-10, chunk_size=chunk_size).solve(guessed)

    for name in ("value", "density", "order_rate"):
        expected = getattr(whole, name)
        torch.testing.assert_close(
            getattr(chunked, name),
            expected,
            rtol=0.0,
            atol=rounding_tolerance(torch.float64)
            * (1.0 + float(expected.abs().max())),
        )
    assert torch.equal(chunked.status.num_iterations, whole.status.num_iterations)


def test_vmap_over_the_guess_equals_the_batched_solve() -> None:
    problem, guess = guessed_batch()
    weights = torch.tensor([[-1.0], [0.0], [1.0]], dtype=torch.float64)

    def solve(weight: torch.Tensor, density: torch.Tensor) -> torch.Tensor:
        guessed = with_density_guess(game_problem(mean_weight=weight), density)
        result: torch.Tensor = FixedPointSolver(**UNROLLED).solve(guessed).density
        return result

    mapped = torch.func.vmap(solve)(weights, guess)
    expected = (
        FixedPointSolver(**UNROLLED).solve(with_density_guess(problem, guess)).density
    )

    torch.testing.assert_close(
        mapped, expected, rtol=0.0, atol=rounding_tolerance(torch.float64)
    )


def test_a_solve_from_a_guess_preserves_device_and_dtype(
    device: torch.device, dtype: torch.dtype
) -> None:
    problem = game_problem(dtype=dtype, device=device.type)
    tol = 1e-10 if dtype == torch.float64 else 1e-3
    solver = FixedPointSolver(tol=tol)
    cold = solver.solve(problem)

    warm = solver.solve(with_density_guess(problem, cold.density))

    assert bool(warm.status.converged)
    assert int(warm.status.num_iterations) == 0
    for tensor in (warm.value, warm.density, warm.order_rate):
        assert tensor.device.type == device.type
        assert tensor.dtype == dtype


def test_half_precision_guess_is_read_in_float32(half_dtype: torch.dtype) -> None:
    problem = game_problem().to(half_dtype)
    guess = FixedPointSolver(tol=1e-2).solve(problem).density

    result = FixedPointSolver(max_iter=1, tol=1e-300).solve(
        with_density_guess(problem, guess)
    )

    assert result.density.dtype == half_dtype
    assert bool(result.density.isfinite().all())


def test_gradients_with_respect_to_the_guess_are_correct() -> None:
    grid = Grid(lower=-2.5, upper=2.5, size=6)
    time_grid = TimeGrid(horizon=0.5, steps=2)
    points = grid.points(dtype=torch.float64)
    density = torch.exp(-0.5 * (points - 0.4) ** 2)
    density = density / midpoint(density, spacing=grid.spacing)
    # Three densities that differ from each other and from the initial one.
    trajectory = torch.stack(
        [torch.roll(density, shift) for shift in (0, 1, -1)]
    ).unsqueeze(0)
    inputs = (
        trajectory.clone().requires_grad_(),
        torch.tensor([[0.5]], dtype=torch.float64, requires_grad=True),
    )

    def solve(guess: torch.Tensor, demand: torch.Tensor) -> tuple[torch.Tensor, ...]:
        problem = FiniteHorizonProblem(
            hamiltonian=LinearQuadraticHamiltonian(1.0, 1.0, 2.0, dtype=torch.float64),
            grid=grid,
            time_grid=time_grid,
            demand=demand,
            volatility=0.6,
            initial_density=density,
            coupling_cost=MeanTargetCouplingCost(2.0, 0.5, dtype=torch.float64),
            density_guess=guess,
        )
        # One damped iteration, so that the result is a mix of the guess and
        # of the density that the guess leads to.
        result = FixedPointSolver(
            relaxation=0.5, max_iter=1, tol=1e-300, newton_iterations=2
        ).solve(problem)
        return result.value, result.density, result.order_rate

    assert gradcheck(solve, inputs)
    assert gradgradcheck(solve, inputs)
    # The first time point of the guess is not read, so its gradient is zero.
    value, _, _ = solve(*inputs)
    (gradient,) = torch.autograd.grad(value.sum(), inputs[0])
    assert bool((gradient[..., 0, :] == 0).all())
    assert float(gradient[..., 1:, :].abs().amax()) > 1e-6


def test_a_guess_adds_no_host_sync(host_sync_counter: HostSyncCounter) -> None:
    problem = game_problem()
    guess = nearby_density()

    with host_sync_counter() as cold:
        FixedPointSolver(max_iter=3, tol=1e-300).solve(problem)
    with host_sync_counter() as warm:
        FixedPointSolver(max_iter=3, tol=1e-300).solve(
            with_density_guess(problem, guess)
        )
    with host_sync_counter() as never:
        FixedPointSolver(max_iter=2, check_interval=5).solve(
            with_density_guess(problem, guess)
        )

    assert warm == cold == ["__bool__"] * 3
    assert never == []


# Budgets.


def test_host_syncs_are_one_per_checkpoint(host_sync_counter: HostSyncCounter) -> None:
    problem = uncoupled_problem()

    with host_sync_counter() as every:
        FixedPointSolver(tol=1e-11, check_interval=1).solve(problem)
    with host_sync_counter() as rarely:
        result = FixedPointSolver(tol=1e-11, check_interval=3).solve(problem)
    with host_sync_counter() as never:
        FixedPointSolver(max_iter=2, check_interval=5).solve(problem)

    assert every == ["__bool__"]
    assert rarely == ["__bool__"]
    assert int(result.status.num_iterations) == 1
    assert never == []


def test_host_syncs_are_one_per_checkpoint_of_each_chunk(
    host_sync_counter: HostSyncCounter,
) -> None:
    demand = torch.tensor([0.3, 0.4, 0.5, 0.6, 0.7], dtype=torch.float64).reshape(
        5, 1, 1
    )
    problem = game_problem(
        time_grid=TimeGrid(horizon=0.5, steps=3), coupled=False, demand=demand
    )

    with host_sync_counter() as checked:
        result = FixedPointSolver(tol=1e-11, chunk_size=2).solve(problem)
    with host_sync_counter() as never:
        FixedPointSolver(max_iter=2, check_interval=5, chunk_size=2).solve(problem)

    # Three chunks, each converged at its first checkpoint.
    assert checked == ["__bool__"] * 3
    assert result.status.num_iterations.tolist() == [1] * 5
    assert never == []


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype")
def test_solve_has_no_synchronising_operator_on_a_gpu() -> None:
    problem = game_problem(device="cuda")
    solver = FixedPointSolver(max_iter=2, check_interval=5)
    solver.solve(problem)
    torch.cuda.synchronize()

    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        solver.solve(problem)
    finally:
        torch.cuda.set_sync_debug_mode(previous)


@pytest.mark.gpu
def test_a_captured_solve_replays_the_eager_solve_on_new_data() -> None:
    problem = game_problem(device="cuda")
    solver = FixedPointSolver(**UNROLLED)
    graph, captured = capture(lambda: solver.solve(problem))
    coupling = problem.coupling_cost
    assert isinstance(coupling, MeanTargetCouplingCost)

    coupling.mean_weight.fill_(-1.0)
    graph.replay()
    torch.cuda.synchronize()

    with as_if_captured():
        expected = solver.solve(problem)
    for name in ("value", "density", "order_rate"):
        assert torch.equal(getattr(captured, name), getattr(expected, name))
    assert torch.equal(captured.status.residual, expected.status.residual)


# Graph capture inside the solver (`cuda_graph=True`).


def assert_equal_results(found: Any, expected: Any) -> None:
    """Assert that two results agree bit for bit, the status included."""
    for name in ("value", "density", "order_rate"):
        assert torch.equal(getattr(found, name), getattr(expected, name))
    for name in ("converged", "num_iterations", "residual"):
        assert torch.equal(getattr(found.status, name), getattr(expected.status, name))


def scenarios_problem(device: str = "cpu") -> FiniteHorizonProblem:
    """Return the game with five mean weights, which converge at different steps."""
    weights = torch.linspace(-1.0, 0.8, 5, dtype=torch.float64, device=device)[:, None]
    return game_problem(device=device, mean_weight=weights)


def test_cuda_graph_off_a_gpu_is_the_eager_solve(
    operation_counter: OperationCounter,
) -> None:
    problem = scenarios_problem()
    options: dict[str, Any] = {"tol": 1e-10, "check_interval": 2}

    with operation_counter() as eager_operations:
        expected = FixedPointSolver(**options).solve(problem)
    with operation_counter() as graph_operations:
        found = FixedPointSolver(**options, cuda_graph=True).solve(problem)

    assert_equal_results(found, expected)
    assert graph_operations == eager_operations


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("check_interval", "max_iter"),
    [(1, 60), (3, 60), (4, 10), (2, 3)],
)
def test_a_graph_solve_equals_the_eager_solve_bit_for_bit(
    check_interval: int, max_iter: int
) -> None:
    # (4, 10) ends with an eager block of two iterations, and (2, 3) has one
    # full block only, so it never captures.
    problem = scenarios_problem("cuda")
    options: dict[str, Any] = {
        "tol": 1e-10,
        "check_interval": check_interval,
        "max_iter": max_iter,
    }

    with as_if_captured():
        expected = FixedPointSolver(**options).solve(problem)
        found = FixedPointSolver(**options, cuda_graph=True).solve(problem)

    assert_equal_results(found, expected)


@pytest.mark.gpu
def test_a_graph_solve_from_a_guess_equals_the_eager_solve_bit_for_bit() -> None:
    problem = scenarios_problem("cuda")
    # The guess of each scenario is the equilibrium of another one, so the
    # solves need several blocks, and the second one is captured.
    guess = FixedPointSolver(tol=1e-10).solve(problem).density.flip(0)
    guessed = with_density_guess(problem, guess)
    options: dict[str, Any] = {"tol": 1e-10, "check_interval": 1}

    with as_if_captured():
        expected = FixedPointSolver(**options).solve(guessed)
        found = FixedPointSolver(**options, cuda_graph=True).solve(guessed)

    assert int(expected.status.num_iterations.max()) > 2
    assert_equal_results(found, expected)


@pytest.mark.gpu
def test_a_graph_solve_differs_from_the_eager_solve_by_rounding_only() -> None:
    problem = scenarios_problem("cuda")

    expected = FixedPointSolver(tol=1e-10).solve(problem)
    found = FixedPointSolver(tol=1e-10, cuda_graph=True).solve(problem)

    assert bool(found.status.converged.all())
    assert torch.equal(found.status.num_iterations, expected.status.num_iterations)
    for name in ("value", "density", "order_rate"):
        torch.testing.assert_close(
            getattr(found, name),
            getattr(expected, name),
            rtol=0.0,
            atol=rounding_tolerance(torch.float64),
        )


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("max_iter", "replays"),
    # Blocks of two: eager, captured and replayed, replayed, eager for the
    # remainder. A solve of one block never captures.
    [(7, 2), (6, 2), (4, 1), (2, 0)],
)
def test_one_graph_is_captured_and_replayed_for_every_later_full_block(
    monkeypatch: pytest.MonkeyPatch,
    host_sync_counter: HostSyncCounter,
    max_iter: int,
    replays: int,
) -> None:
    problem = scenarios_problem("cuda")
    solver = FixedPointSolver(
        tol=1e-300, max_iter=max_iter, check_interval=2, cuda_graph=True
    )
    spy = GraphSpy(monkeypatch)

    with host_sync_counter() as syncs:
        solver.solve(problem)

    assert (spy.captures, spy.replays) == (int(replays > 0), replays)
    # One host read per checkpoint, as in an eager solve, and the one device
    # synchronisation of `torch.cuda.graph` per capture.
    assert syncs == ["__bool__"] * (max_iter // 2)
    assert spy.synchronizations == spy.captures


@pytest.mark.gpu
def test_a_solve_recorded_by_autograd_runs_eagerly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def problem() -> FiniteHorizonProblem:
        demand = nn.Parameter(torch.tensor(0.5, dtype=torch.float64, device="cuda"))
        return game_problem(device="cuda", demand=demand)

    solver = FixedPointSolver(tol=1e-300, max_iter=4, check_interval=1)
    graphed = FixedPointSolver(
        tol=1e-300, max_iter=4, check_interval=1, cuda_graph=True
    )
    recorded, expected = problem(), problem()
    spy = GraphSpy(monkeypatch)

    graphed.solve(recorded).density.sum().backward()
    solver.solve(expected).density.sum().backward()
    assert spy.captures == 0
    found, reference = recorded.demand.grad, expected.demand.grad
    assert found is not None
    assert reference is not None
    assert torch.equal(found, reference)

    with torch.no_grad():
        graphed.solve(recorded)
    assert spy.captures == 1


@pytest.mark.gpu
def test_vmap_of_a_graph_solve_runs_eagerly(monkeypatch: pytest.MonkeyPatch) -> None:
    demands = torch.tensor([0.3, 0.6], dtype=torch.float64, device="cuda")
    solver = FixedPointSolver(tol=1e-300, max_iter=4, check_interval=1, cuda_graph=True)
    spy = GraphSpy(monkeypatch)

    def density(demand: torch.Tensor) -> torch.Tensor:
        return solver.solve(game_problem(device="cuda", demand=demand)).density

    found = torch.func.vmap(density)(demands)

    assert spy.captures == 0
    expected = solver.solve(game_problem(device="cuda", demand=demands[:, None, None]))
    torch.testing.assert_close(
        found, expected.density, rtol=0.0, atol=rounding_tolerance(torch.float64)
    )


@pytest.mark.gpu
def test_a_chunked_graph_solve_equals_the_chunked_eager_solve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    problem = scenarios_problem("cuda")
    options: dict[str, Any] = {"tol": 1e-10, "chunk_size": 2}

    with as_if_captured():
        expected = FixedPointSolver(**options).solve(problem)
        spy = GraphSpy(monkeypatch)
        found = FixedPointSolver(**options, cuda_graph=True).solve(problem)

    assert_equal_results(found, expected)
    # Five scenarios in chunks of two: each chunk captures its own graph.
    assert spy.captures == 3


@pytest.mark.gpu
def test_a_graph_solve_allocates_no_more_than_the_eager_solve() -> None:
    problem = memory_problem(64, 10).to("cuda")
    options: dict[str, Any] = {"tol": 1e-300, "max_iter": 3, "check_interval": 1}
    peaks = []
    for cuda_graph in (False, True):
        solver = FixedPointSolver(**options, cuda_graph=cuda_graph)
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        result = solver.solve(problem)
        torch.cuda.synchronize()
        peaks.append(torch.cuda.max_memory_allocated() - baseline)
        del result
        assert torch.cuda.memory_allocated() == baseline

    assert peaks[1] <= peaks[0]


def memory_problem(scenarios: int, steps: int) -> FiniteHorizonProblem:
    """Return the game on 201 points with one scenario per mean weight."""
    return game_problem(
        grid=Grid(lower=-6.0, upper=8.0, size=201),
        time_grid=TimeGrid(horizon=1.0, steps=steps),
        mean_weight=torch.linspace(-1.0, 1.0, scenarios, dtype=torch.float64)[:, None],
    )


# Every iteration reaches the same peak, so one iteration measures it.
ONE_ITERATION: dict[str, Any] = {"max_iter": 1, "tol": 1e-300, "check_interval": 2}


@pytest.mark.parametrize(("scenarios", "steps"), [(64, 10), (16, 40)])
def test_peak_memory_of_a_solve_stays_within_twelve_and_a_half_trajectories(
    scenarios: int, steps: int
) -> None:
    # Measured 10.2 and 10.8 trajectories, the same on the CPU and the GPU.
    # The state of a solve is two trajectories, and the residual over all
    # time points adds the rest.
    problem = memory_problem(scenarios, steps)

    with MemoryRecorder() as memory:
        FixedPointSolver(**ONE_ITERATION).solve(problem)

    trajectory = 8 * scenarios * (steps + 1) * problem.grid.size
    assert memory.max_memory_allocated <= 12.5 * trajectory
    assert memory.memory_allocated == 0


def test_a_guess_does_not_raise_the_peak_memory_of_a_solve() -> None:
    problem = memory_problem(8, 20)
    guess = FixedPointSolver(**ONE_ITERATION).solve(problem).density

    with MemoryRecorder() as cold:
        FixedPointSolver(**ONE_ITERATION).solve(problem)
    with MemoryRecorder() as warm:
        FixedPointSolver(**ONE_ITERATION).solve(with_density_guess(problem, guess))

    # The start is the guess after the initial density, a copy of one
    # trajectory in place of a view. It is the density of the state, which
    # the first iteration holds as every later one holds its own.
    trajectory = 8 * 8 * 21 * problem.grid.size
    assert warm.max_memory_allocated <= cold.max_memory_allocated + trajectory
    assert warm.max_memory_allocated <= 12.5 * trajectory
    assert warm.memory_allocated == 0


@pytest.mark.parametrize(
    ("scenarios", "steps", "chunk_size"), [(32, 10, 8), (16, 20, 8)]
)
def test_peak_memory_of_a_chunked_solve_stays_within_three_outputs_and_a_chunk(
    scenarios: int, steps: int, chunk_size: int
) -> None:
    # Measured 185.6 and 140.6 trajectories of one scenario: the three
    # outputs of every scenario, and 11.2 and 11.6 for each scenario of the
    # chunk being solved, the peak of a solve of that size.
    problem = memory_problem(scenarios, steps)

    with MemoryRecorder() as memory:
        FixedPointSolver(**ONE_ITERATION, chunk_size=chunk_size).solve(problem)

    trajectory = 8 * (steps + 1) * problem.grid.size
    bound = (3 * scenarios + 13 * chunk_size) * trajectory
    assert memory.max_memory_allocated <= bound
    assert memory.memory_allocated == 0


def test_operation_count_per_iteration_is_fixed(
    operation_counter: OperationCounter,
) -> None:
    problem = uncoupled_problem()
    counts = []
    for max_iter in (1, 2):
        with operation_counter() as operations:
            FixedPointSolver(max_iter=max_iter, tol=1e-300, check_interval=5).solve(
                problem
            )
        counts.append(len(operations))

    # An iteration is one FP sweep and one HJB sweep of 3 steps, the update,
    # the freezing and the residual. Shapes fix the count.
    assert counts[1] - counts[0] == OPERATIONS_PER_ITERATION


@pytest.mark.parametrize("scenarios", [2, 3, 4])
def test_each_chunk_costs_one_solve_and_three_copies(
    operation_counter: OperationCounter, scenarios: int
) -> None:
    def problem(count: int) -> FiniteHorizonProblem:
        demand = torch.linspace(0.3, 0.7, count, dtype=torch.float64)[:, None, None]
        return game_problem(
            time_grid=TimeGrid(horizon=0.5, steps=3), coupled=False, demand=demand
        )

    solver = FixedPointSolver(max_iter=1, tol=1e-300, check_interval=5, chunk_size=1)
    single, batched = problem(1), problem(scenarios)
    with operation_counter() as alone:
        solver.solve(single)
    with operation_counter() as chunked:
        solver.solve(batched)

    # A copy of the value, the density and the order rate into the outputs
    # per chunk, and the allocation of the outputs and the concatenation of
    # the three fields of the status once.
    assert len(chunked) == scenarios * (len(alone) + 3) + 6


# Aitken's rule.

# Operations of one iteration with Aitken's rule on the uncoupled game: 19
# more than a plain iteration, for the gap, the two inner products of the
# rule and its bounds.
AITKEN_OPERATIONS_PER_ITERATION = OPERATIONS_PER_ITERATION + 19


@pytest.mark.parametrize(
    ("congestion_cost", "size", "steps"),
    [
        (8.0, 41, 8),
        (32.0, 41, 8),
        pytest.param(8.0, 81, 20, marks=pytest.mark.slow),
    ],
)
def test_aitken_solves_a_strong_congestion_without_a_tuned_relaxation(
    congestion_cost: float, size: int, steps: int
) -> None:
    # The fixed relaxation that these games need falls from 0.5 to 0.25 and
    # to 0.1 (D173). The rule starts from the plain iteration.
    game = replace(CONGESTION, coupling=congestion_cost, size=size, steps=steps)
    problem = game.problem()
    solver = FixedPointSolver(
        acceleration="aitken", max_iter=60, tol=1e-9, newton_iterations=6
    )

    result = solver.solve(problem)

    assert bool(result.status.converged)
    mass = midpoint(result.density, spacing=problem.grid.spacing)
    torch.testing.assert_close(
        mass, torch.ones_like(mass), rtol=0.0, atol=rounding_tolerance(torch.float64)
    )
    assert bool((result.density >= 0.0).all())


def test_aitken_reaches_the_equilibrium_of_a_fixed_relaxation_sooner() -> None:
    problem = CONGESTION.problem()
    options: dict[str, Any] = {"tol": 1e-10, "max_iter": 100, "newton_iterations": 6}

    damped = FixedPointSolver(relaxation=0.5, **options).solve(problem)
    aitken = FixedPointSolver(acceleration="aitken", **options).solve(problem)

    assert bool(damped.status.converged)
    assert bool(aitken.status.converged)
    assert int(aitken.status.num_iterations) < int(damped.status.num_iterations)
    for field in ("value", "density", "order_rate"):
        torch.testing.assert_close(
            getattr(aitken, field), getattr(damped, field), rtol=0.0, atol=1e-8
        )


def test_aitken_solves_a_game_without_coupling_in_two_iterations() -> None:
    # The response does not depend on the density, so the gap shrinks by
    # 1 - omega in the first step and the rule returns the relaxation 1.
    problem = uncoupled_problem()
    reference = FixedPointSolver(tol=1e-11).solve(problem)

    damped = FixedPointSolver(relaxation=0.25, tol=1e-11, max_iter=2).solve(problem)
    aitken = FixedPointSolver(
        relaxation=0.25, acceleration="aitken", tol=1e-11, max_iter=2
    ).solve(problem)

    assert not bool(damped.status.converged)
    assert bool(aitken.status.converged)
    assert int(aitken.status.num_iterations) == 2
    torch.testing.assert_close(aitken.density, reference.density, rtol=0.0, atol=1e-12)


def test_aitken_keeps_its_relaxation_once_the_gap_stops_changing() -> None:
    # From the plain first step the gap of the uncoupled game is exactly
    # zero, and so is its change in every later iteration.
    problem = uncoupled_problem()
    options: dict[str, Any] = {"max_iter": 5, "tol": 1e-300, "check_interval": 6}

    plain = FixedPointSolver(**options).solve(problem)
    aitken = FixedPointSolver(acceleration="aitken", **options).solve(problem)

    assert_equal_results(aitken, plain)


def test_batched_solve_with_aitken_equals_looped_solves() -> None:
    weights = torch.tensor([[-2.0], [0.0], [1.0]], dtype=torch.float64)
    solver = FixedPointSolver(acceleration="aitken", tol=1e-10)
    batched = solver.solve(game_problem(mean_weight=weights))

    assert bool(batched.status.converged.all())
    counts = set()
    for scenario in range(3):
        single = solver.solve(game_problem(mean_weight=float(weights[scenario])))
        for name in ("value", "density", "order_rate"):
            torch.testing.assert_close(
                getattr(batched, name)[scenario],
                getattr(single, name),
                rtol=0.0,
                atol=rounding_tolerance(torch.float64),
            )
        assert batched.status.num_iterations[scenario] == single.status.num_iterations
        counts.add(int(single.status.num_iterations))
    # Each scenario has its own relaxation and converges at its own iteration.
    assert len(counts) > 1


def test_result_with_aitken_does_not_depend_on_check_interval() -> None:
    weights = torch.tensor([[-2.0], [1.0]], dtype=torch.float64)
    problem = game_problem(mean_weight=weights)

    every = FixedPointSolver(acceleration="aitken", tol=1e-10).solve(problem)
    rarely = FixedPointSolver(acceleration="aitken", tol=1e-10, check_interval=7).solve(
        problem
    )

    for name in ("value", "density", "order_rate"):
        assert torch.equal(getattr(every, name), getattr(rarely, name))
    assert torch.equal(every.status.num_iterations, rarely.status.num_iterations)


def test_chunked_solve_with_aitken_equals_the_solve_of_the_whole_batch() -> None:
    problem = mixed_batch_problem()
    options: dict[str, Any] = {"acceleration": "aitken", "tol": 1e-10}

    whole = FixedPointSolver(**options).solve(problem)
    chunked = FixedPointSolver(**options, chunk_size=4).solve(problem)

    assert bool(whole.status.converged.all())
    for name in ("value", "density", "order_rate"):
        torch.testing.assert_close(
            getattr(chunked, name),
            getattr(whole, name),
            rtol=0.0,
            atol=rounding_tolerance(torch.float64),
        )
    assert torch.equal(chunked.status.num_iterations, whole.status.num_iterations)


def test_vmap_of_a_solve_with_aitken_equals_the_batched_solve() -> None:
    weights = torch.tensor([[-2.0], [0.0], [1.0]], dtype=torch.float64)
    solver = FixedPointSolver(acceleration="aitken", max_iter=6, tol=1e-300)

    def solve(weight: torch.Tensor) -> torch.Tensor:
        return solver.solve(game_problem(mean_weight=weight)).density

    density = torch.func.vmap(solve)(weights)
    batched = solver.solve(game_problem(mean_weight=weights)).density

    torch.testing.assert_close(
        density, batched, rtol=0.0, atol=rounding_tolerance(torch.float64)
    )


def test_solve_with_aitken_preserves_device_and_dtype(
    device: torch.device, dtype: torch.dtype
) -> None:
    problem = game_problem(dtype=dtype, device=device.type, mean_weight=-2.0)
    tol = 1e-10 if dtype == torch.float64 else 1e-3

    result = FixedPointSolver(acceleration="aitken", tol=tol).solve(problem)

    assert bool(result.status.converged)
    for tensor in (result.value, result.density, result.order_rate):
        assert tensor.shape == (1, 11, GRID.size)
        assert tensor.device.type == device.type
        assert tensor.dtype == dtype
    assert result.status.residual.device.type == device.type


@pytest.mark.slow
def test_gradients_of_an_unrolled_solve_with_aitken_are_correct() -> None:
    grid = Grid(lower=-2.5, upper=2.5, size=6)
    points = grid.points(dtype=torch.float64)
    density = torch.exp(-0.5 * (points - 0.4) ** 2)
    inputs = tuple(
        torch.tensor(value, dtype=torch.float64).requires_grad_()
        for value in (
            *([cost] for cost in GRADIENT_COSTS["order_rate"]),
            [[0.5]],
            [0.6],
            [2.0],
            [-1.5],
            (density / midpoint(density, spacing=grid.spacing)).tolist(),
            (0.1 * (points - 0.3) ** 2).tolist(),
        )
    )

    def solve(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
        *costs, demand, volatility, deviation_cost, mean_weight, initial, terminal = (
            tensors
        )
        problem = FiniteHorizonProblem(
            hamiltonian=OrderRateHamiltonian(*costs),
            grid=grid,
            time_grid=TimeGrid(horizon=0.5, steps=2),
            demand=demand,
            volatility=volatility,
            initial_density=initial,
            terminal_cost=terminal,
            coupling_cost=MeanTargetCouplingCost(deviation_cost, mean_weight),
        )
        # Three iterations, so two relaxations come from the rule.
        result = FixedPointSolver(
            acceleration="aitken", max_iter=3, tol=1e-300, newton_iterations=2
        ).solve(problem)
        return result.value, result.density, result.order_rate

    assert gradcheck(solve, inputs)
    assert gradgradcheck(solve, inputs)


def test_host_syncs_with_aitken_are_one_per_checkpoint(
    host_sync_counter: HostSyncCounter,
) -> None:
    problem = game_problem(mean_weight=-2.0)

    with host_sync_counter() as every:
        result = FixedPointSolver(acceleration="aitken", tol=1e-10).solve(problem)
    with host_sync_counter() as never:
        FixedPointSolver(acceleration="aitken", max_iter=2, check_interval=5).solve(
            problem
        )

    assert bool(result.status.converged)
    assert every == ["__bool__"] * int(result.status.num_iterations)
    assert never == []


def test_operation_count_per_iteration_with_aitken_is_fixed(
    operation_counter: OperationCounter,
) -> None:
    problem = uncoupled_problem()
    counts = []
    for max_iter in (1, 2):
        with operation_counter() as operations:
            FixedPointSolver(
                acceleration="aitken", max_iter=max_iter, tol=1e-300, check_interval=5
            ).solve(problem)
        counts.append(len(operations))

    assert counts[1] - counts[0] == AITKEN_OPERATIONS_PER_ITERATION


@pytest.mark.parametrize(("scenarios", "steps"), [(64, 10), (16, 40)])
def test_peak_memory_of_a_solve_with_aitken_stays_within_thirteen_and_a_half(
    scenarios: int, steps: int
) -> None:
    # Measured 11.2 and 11.8 trajectories, one more than the plain solve:
    # the gap, which the state carries next to the pair.
    problem = memory_problem(scenarios, steps)

    with MemoryRecorder() as memory:
        FixedPointSolver(acceleration="aitken", **ONE_ITERATION).solve(problem)

    trajectory = 8 * scenarios * (steps + 1) * problem.grid.size
    assert memory.max_memory_allocated <= 13.5 * trajectory
    assert memory.memory_allocated == 0


@pytest.mark.gpu
@pytest.mark.parametrize(("check_interval", "max_iter"), [(1, 40), (3, 40), (4, 10)])
def test_a_graph_solve_with_aitken_equals_the_eager_solve_bit_for_bit(
    check_interval: int, max_iter: int
) -> None:
    problem = scenarios_problem("cuda")
    options: dict[str, Any] = {
        "acceleration": "aitken",
        "tol": 1e-10,
        "check_interval": check_interval,
        "max_iter": max_iter,
    }

    with as_if_captured():
        expected = FixedPointSolver(**options).solve(problem)
        found = FixedPointSolver(**options, cuda_graph=True).solve(problem)

    assert_equal_results(found, expected)


# Truncation by the grid (issue #77).

TRUNCATING_GRID = Grid(lower=-4.0, upper=8.0, size=49)


def truncated_problem(demand: torch.Tensor | float = 2.0) -> FiniteHorizonProblem:
    """Return nodes whose ordering at the demand costs more than any backlog.

    Ordering at the demand 2 costs $c D^2 / 2 = 2$ per unit of time, and the
    backlog at the lower end of `TRUNCATING_GRID` costs $b |x_0| = 2$, so
    the density moves to that end within the horizon and stays there. With
    a demand of 0.5 it stays inside the grid. A tensor of demands has one
    entry per node.
    """
    points = TRUNCATING_GRID.points(dtype=torch.float64)
    density = torch.exp(-2.0 * (points - 1.0) ** 2)
    density = density / midpoint(density, spacing=TRUNCATING_GRID.spacing)
    nodes = demand.numel() if isinstance(demand, torch.Tensor) else 1
    return FiniteHorizonProblem(
        hamiltonian=OrderRateHamiltonian(1.0, 0.5, 0.5, dtype=torch.float64),
        grid=TRUNCATING_GRID,
        time_grid=TimeGrid(horizon=4.0, steps=16),
        demand=demand.reshape(nodes, 1) if isinstance(demand, torch.Tensor) else demand,
        volatility=0.5,
        initial_density=density.expand(nodes, -1),
    )


def test_validate_warns_when_the_grid_truncates_the_density() -> None:
    solver = FixedPointSolver(tol=1e-10, validate=True)

    with pytest.warns(
        UserWarning,
        match=r"time point reaches 100% .* lower end of the grid \[-4.0, 8.0\]",
    ):
        result = solver.solve(truncated_problem())

    # The solve converges and every density has mass one, so neither shows
    # that the mass has piled up at the lower end.
    assert bool(result.status.converged)
    mass = midpoint(result.density, spacing=TRUNCATING_GRID.spacing)
    torch.testing.assert_close(mass, torch.ones_like(mass), rtol=0.0, atol=1e-12)
    ratios = result.relative_boundary_density()
    assert ratios.shape == (1, 17, 2)
    assert float(ratios[0, 0, 0]) < 1e-20
    assert float(ratios[0, -1, 0]) == 1.0
    assert bool((ratios[0, 1:, 0] >= ratios[0, :-1, 0]).all())
    assert float(ratios[..., 1].max()) < 1e-10


def test_without_validate_a_truncated_density_raises_no_warning() -> None:
    # Warnings are errors in the test suite.
    result = FixedPointSolver(tol=1e-10).solve(truncated_problem())

    assert float(result.relative_boundary_density()[0, -1, 0]) == 1.0


def test_validate_is_silent_when_every_density_decays_inside_the_grid() -> None:
    result = FixedPointSolver(tol=1e-10, validate=True).solve(game_problem())

    assert bool(result.status.converged)
    assert float(result.relative_boundary_density().max()) < 1e-10


def test_validate_reports_the_named_game_that_stays_at_the_upper_end() -> None:
    # Measured 0.8% of the peak at the upper end, where the initial density
    # of the game already has 0.7%.
    with pytest.warns(
        UserWarning, match=r"upper end of the grid \[-6.0, 8.0\]"
    ) as caught:
        result = FixedPointSolver(tol=1e-9, validate=True).solve(UPPER_END.problem())

    assert len(caught) == 1
    assert bool(result.status.converged.all())
    ratios = result.relative_boundary_density()
    assert 1e-3 < float(ratios[..., 1].max()) < 1e-2
    assert float(ratios[..., 0].max()) < 1e-20


def test_validate_warns_once_per_end_for_one_truncated_node_among_several() -> None:
    problem = truncated_problem(torch.tensor([0.5, 2.0, 0.5], dtype=torch.float64))

    with pytest.warns(UserWarning, match="lower end") as caught:
        result = FixedPointSolver(tol=1e-10, validate=True).solve(problem)

    assert len(caught) == 1
    ratios = result.relative_boundary_density()
    assert ratios.shape == (3, 17, 2)
    assert float(ratios[1, -1, 0]) == 1.0
    assert float(ratios[[0, 2]].max()) < 1e-3


@pytest.mark.parametrize("chunk_size", [None, 2])
def test_validate_reads_one_value_on_the_host(
    host_sync_counter: HostSyncCounter, chunk_size: int | None
) -> None:
    weights = torch.tensor([[-1.0], [0.0], [1.0]], dtype=torch.float64)
    problem = game_problem(mean_weight=weights)
    options: dict[str, Any] = {"tol": 1e-10, "chunk_size": chunk_size}

    with host_sync_counter() as plain:
        FixedPointSolver(**options).solve(problem)
    with host_sync_counter() as validated:
        FixedPointSolver(**options, validate=True).solve(problem)

    # One read for the whole batch, also when it is solved in two chunks.
    assert validated == [*plain, "tolist"]


def test_validate_is_skipped_inside_vmap() -> None:
    solver = FixedPointSolver(max_iter=1, tol=1e-300, check_interval=5, validate=True)

    def ratios(demand: torch.Tensor) -> torch.Tensor:
        return solver.solve(truncated_problem(demand)).relative_boundary_density()

    # No value can be read under the map, so no warning, and no error.
    mapped = torch.func.vmap(ratios)(torch.tensor([2.0, 2.5], dtype=torch.float64))

    assert mapped.shape == (2, 1, 17, 2)
    assert mapped[:, 0, -1, 0].tolist() == [1.0, 1.0]


def test_validate_warns_on_a_density_that_is_not_a_number() -> None:
    # Written as `not ratio <= bound`, so a solve that has blown up warns.
    problem = truncated_problem()
    with torch.no_grad():
        problem.initial_density[0, 3] = float("nan")

    with pytest.warns(UserWarning, match="reaches nan%"):
        FixedPointSolver(max_iter=1, validate=True).solve(problem)


# Options.


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"relaxation": 0.0}, ValueError, "relaxation"),
        ({"relaxation": 1.5}, ValueError, r"relaxation in \(0, 1\]"),
        ({"relaxation": float("nan")}, ValueError, "relaxation"),
        ({"relaxation": "half"}, TypeError, "relaxation"),
        ({"max_iter": 0}, ValueError, "max_iter"),
        ({"max_iter": 2.0}, TypeError, "max_iter"),
        ({"tol": 0.0}, ValueError, "tol"),
        ({"check_interval": 0}, ValueError, "check_interval"),
        ({"newton_iterations": 0}, ValueError, "newton_iterations"),
        ({"chunk_size": 0}, ValueError, "chunk_size"),
        ({"chunk_size": 2.0}, TypeError, "chunk_size"),
        ({"cuda_graph": 1}, TypeError, "cuda_graph"),
        ({"validate": 1}, TypeError, "validate"),
        ({"acceleration": True}, TypeError, "acceleration"),
        ({"acceleration": "anderson"}, ValueError, "None or 'aitken'"),
    ],
)
def test_options_are_validated(
    options: dict[str, Any], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        FixedPointSolver(**options)


def test_a_problem_of_another_type_is_rejected() -> None:
    with pytest.raises(TypeError, match="FiniteHorizonProblem"):
        FixedPointSolver().solve(torch.zeros(3))  # type: ignore[arg-type]


def test_repr_shows_the_options() -> None:
    assert repr(FixedPointSolver(relaxation=0.5, max_iter=7)) == (
        "FixedPointSolver(relaxation=0.5, acceleration=None, max_iter=7, tol=1e-08, "
        "check_interval=1, newton_iterations=4, chunk_size=None, cuda_graph=False, "
        "validate=False)"
    )
    assert "acceleration='aitken'" in repr(FixedPointSolver(acceleration="aitken"))
    assert repr(
        FixedPointSolver(chunk_size=64, cuda_graph=True, validate=True)
    ).endswith("chunk_size=64, cuda_graph=True, validate=True)")
