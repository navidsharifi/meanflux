"""Tests for `meanflux.solvers.newton`.

The references are the Gaussian equilibrium of the mean-target
linear-quadratic game in `tests/oracles.py`, the implicit steps of
`meanflux.numerics`, which the returned pair must satisfy one by one, and
the solution of `FixedPointSolver`, which solves the same discrete system.
"""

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
    GaussSeidelSolver,
    Grid,
    LinearQuadraticHamiltonian,
    MeanTargetCouplingCost,
    NewtonSolver,
    OrderRateHamiltonian,
    SupplyNetwork,
    TimeGrid,
)
from meanflux.numerics import (
    fokker_planck_step,
    hjb_step,
    midpoint,
    one_sided_differences,
)
from meanflux.numerics.tridiagonal import _reduction_levels
from tests.fixture_types import HostSyncCounter, OperationCounter
from tests.instances import (
    CONGESTION,
    INSTANCES,
    MEAN_TARGET_GAME,
    Instance,
    batched_problem,
)
from tests.oracles import linear_quadratic_equilibrium
from tests.strategies import EXAMPLES, instances, replay
from tests.tolerances import rounding_tolerance
from tools.operations import MemoryRecorder

GAME = MEAN_TARGET_GAME

GRID = Grid(lower=-6.0, upper=8.0, size=57)
TIME_GRID = TimeGrid(horizon=1.0, steps=10)

# Tensor operations of one iteration on `game_problem()` with the default of
# ten GMRES iterations, and of one more GMRES iteration, pinned (see
# `test_operation_count_per_iteration_is_fixed`).
OPERATIONS_PER_ITERATION = 7406
OPERATIONS_PER_GMRES_ITERATION = 478
# Operations of one iteration without a coupling cost, where the matrix of
# the Newton system is the identity and no sweep is made for it.
OPERATIONS_PER_UNCOUPLED_ITERATION = 1403

# A solve with a fixed number of iterations: the flags are never read.
UNROLLED: dict[str, Any] = {"max_iter": 2, "tol": 1e-300, "check_interval": 5}

FIELDS = ("value", "density", "order_rate")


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
    """Return a control problem, which the start of the solver solves."""
    return game_problem(
        time_grid=TimeGrid(horizon=0.5, steps=3), coupled=False, device=device
    )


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


def assert_solves_the_discrete_system(
    problem: FiniteHorizonProblem,
    value: torch.Tensor,
    density: torch.Tensor,
    *,
    atol: float,
    paths: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """Check a pair of one node, shape `(Nt + 1, Nx)`, step by step.

    Each value must be the implicit HJB step of the next one, with the
    coupling cost at the next density (Achdou and Capuzzo-Dolcetta), and
    each density the implicit FP step of the one before. With `paths`, the
    demand and the fill factor of step `n` are their values at `t_n`.
    """
    grid = problem.grid
    coupling_cost = problem.coupling_cost
    assert coupling_cost is not None
    for index in range(problem.time_grid.steps):
        options: dict[str, Any] = {
            "hamiltonian": problem.hamiltonian,
            "demand": problem.demand if paths is None else paths[0][:, index],
            "diffusion": 0.5 * problem.volatility**2,
            "step_size": problem.time_grid.step_size,
            "spacing": grid.spacing,
        }
        if paths is not None:
            options["fill_factor"] = paths[1][:, index]
        cost = problem.hamiltonian.running_cost(grid) + coupling_cost(
            density[index + 1][None], grid=grid
        )
        earlier = hjb_step(value[index + 1][None], cost, newton_iterations=8, **options)
        later = fokker_planck_step(density[index][None], value[index][None], **options)
        torch.testing.assert_close(earlier[0], value[index], rtol=0.0, atol=atol)
        torch.testing.assert_close(later[0], density[index + 1], rtol=0.0, atol=atol)


# Agreement with the closed form and with the discrete system.


def errors(size: int, steps: int) -> tuple[float, ...]:
    """Solve the game and return the errors against the closed form."""
    grid = Grid(lower=-6.0, upper=8.0, size=size)
    solution = linear_quadratic_equilibrium(horizon=1.0, steps=steps, **GAME)
    result = NewtonSolver(tol=1e-10).solve(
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
    problem = game_problem() if coupling == "mean_target" else CONGESTION.problem()

    result = NewtonSolver(tol=1e-11).solve(problem)

    assert bool(result.status.converged)
    assert_solves_the_discrete_system(
        problem,
        result.value[0],
        result.density[0],
        atol=2e-11 * problem.time_grid.step_size,
    )


@given(instance=instances())
@settings(max_examples=EXAMPLES)
@replay("instance", INSTANCES)
def test_a_game_without_coupling_is_solved_by_the_start(instance: Instance) -> None:
    # The HJB equation does not read the density, so the backward sweep of
    # the start solves the discrete system, and no Newton step is counted.
    problem = replace(instance, coupling=None).problem()

    status = NewtonSolver(tol=1e-9, newton_iterations=8).solve(problem).status

    assert bool(status.converged)
    assert int(status.num_iterations) == 0


@pytest.mark.parametrize("instance", INSTANCES, ids=lambda item: item.name)
def test_every_named_game_is_solved_within_eight_iterations(
    instance: Instance,
) -> None:
    # Measured 0 to 6 iterations, also on the games where the plain
    # fixed-point iteration does not converge.
    result = NewtonSolver(tol=1e-9).solve(instance.problem())

    assert bool(result.status.converged)
    assert int(result.status.num_iterations) <= 8
    assert bool((result.density >= 0).all())


@pytest.mark.parametrize(
    ("problem", "relaxation"),
    [
        # A strongly monotone coupling makes the plain iteration overshoot.
        (
            game_problem(time_grid=TimeGrid(horizon=2.0, steps=10), mean_weight=-2.0),
            0.5,
        ),
        # A congestion cost under which the plain iteration oscillates.
        (replace(CONGESTION, coupling=8.0, size=21, steps=4).problem(), 0.5),
    ],
    ids=["anti_herding", "strong_congestion"],
)
def test_newton_solves_the_games_where_the_plain_fixed_point_diverges(
    problem: FiniteHorizonProblem, relaxation: float
) -> None:
    plain = FixedPointSolver(max_iter=40, newton_iterations=8).solve(problem).status
    damped = FixedPointSolver(
        relaxation=relaxation, max_iter=200, tol=1e-11, newton_iterations=8
    ).solve(problem)

    result = NewtonSolver(tol=1e-11).solve(problem)

    assert not bool(plain.converged)
    assert bool(damped.status.converged)
    assert bool(result.status.converged)
    assert int(result.status.num_iterations) <= 6
    # Both couplings are monotone, so the discrete system has one solution.
    for name in FIELDS:
        torch.testing.assert_close(
            getattr(result, name), getattr(damped, name), rtol=0.0, atol=1e-9, msg=name
        )


def test_residual_falls_below_the_floor_of_the_fixed_point_iteration() -> None:
    # The fixed-point iteration solves each HJB step with four Newton
    # iterations, which leaves a residual near 3e-12 here (issue #63).
    # Newton's method on all time steps has no inner iteration and stops
    # near 3e-13. Both floors move with the platform, so they are compared
    # with each other after a fixed number of iterations.
    problem = game_problem()

    fixed_point = FixedPointSolver(max_iter=40, tol=1e-300, check_interval=41)
    newton = NewtonSolver(max_iter=8, tol=1e-300, check_interval=9)

    floor = float(fixed_point.solve(problem).status.residual)
    assert float(newton.solve(problem).status.residual) < floor / 3


def test_local_coupling_of_zero_cost_gives_the_uncoupled_solve() -> None:
    coupled = NewtonSolver(tol=1e-11).solve(replace(CONGESTION, coupling=0.0).problem())
    uncoupled = NewtonSolver(tol=1e-11).solve(
        replace(CONGESTION, coupling=None).problem()
    )

    for field in FIELDS:
        torch.testing.assert_close(
            getattr(coupled, field), getattr(uncoupled, field), rtol=0.0, atol=1e-12
        )


@pytest.mark.parametrize("gmres_iterations", [1, 2, 5, 20])
def test_solution_does_not_depend_on_the_gmres_iterations(
    gmres_iterations: int,
) -> None:
    # Fewer GMRES iterations give shorter steps towards the same solution:
    # with one, the step is a damped fixed-point step in the value.
    problem = CONGESTION.problem()
    expected = NewtonSolver(tol=1e-11).solve(problem)

    result = NewtonSolver(tol=1e-11, gmres_iterations=gmres_iterations).solve(problem)

    assert bool(result.status.converged)
    for name in FIELDS:
        torch.testing.assert_close(
            getattr(result, name), getattr(expected, name), rtol=0.0, atol=1e-10
        )


def test_more_gmres_iterations_do_not_take_more_newton_iterations() -> None:
    # Measured 20, 9, 5 and 4 Newton iterations.
    counts = [
        int(
            NewtonSolver(tol=1e-11, gmres_iterations=gmres_iterations)
            .solve(CONGESTION.problem())
            .status.num_iterations
        )
        for gmres_iterations in (1, 2, 5, 10)
    ]

    assert counts == sorted(counts, reverse=True)
    assert counts[0] > 2 * counts[-1]


def test_too_few_newton_iterations_of_the_start_are_corrected() -> None:
    # One Newton iteration per step leaves an error in the start. The
    # iteration works on the equations themselves, so it removes that error,
    # where `FixedPointSolver` keeps one in every HJB sweep.
    problem = game_problem(time_grid=TimeGrid(horizon=2.0, steps=10))

    rough = NewtonSolver(tol=1e-11, newton_iterations=1).solve(problem)
    expected = NewtonSolver(tol=1e-11).solve(problem)

    assert bool(rough.status.converged)
    for name in FIELDS:
        torch.testing.assert_close(
            getattr(rough, name), getattr(expected, name), rtol=0.0, atol=1e-10
        )


# Paths in time and several nodes.


def test_a_constant_path_equals_its_single_value() -> None:
    size = TIME_GRID.size
    solver = NewtonSolver(tol=1e-10)
    constant = solver.solve(
        path_problem(
            demand=torch.full((1, 1), 0.5, dtype=torch.float64), fill_factor=0.8
        )
    )
    path = solver.solve(
        path_problem(
            demand=torch.full((1, size), 0.5, dtype=torch.float64),
            fill_factor=torch.full((1, size), 0.8, dtype=torch.float64),
        )
    )

    for name in FIELDS:
        assert torch.equal(getattr(path, name), getattr(constant, name)), name


def test_the_last_point_of_the_demand_is_not_used() -> None:
    demand = demand_path()
    changed = demand.clone()
    changed[..., -1] = 5.0
    solver = NewtonSolver(tol=1e-10)

    expected = solver.solve(path_problem(demand=demand))
    found = solver.solve(path_problem(demand=changed))

    for name in FIELDS:
        assert torch.equal(getattr(found, name), getattr(expected, name)), name


def test_returned_pair_solves_the_discrete_system_with_paths_in_time() -> None:
    demand, fill = demand_path(), fill_path()
    problem = path_problem(demand=demand, fill_factor=fill)

    result = NewtonSolver(tol=1e-11).solve(problem)

    assert bool(result.status.converged)
    assert_solves_the_discrete_system(
        problem,
        result.value[0],
        result.density[0],
        atol=2e-11 * problem.time_grid.step_size,
        paths=(demand, fill),
    )
    forward, backward = one_sided_differences(result.value[0], spacing=GRID.spacing)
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
    solver = NewtonSolver(tol=1e-11)

    rationed = solver.solve(path_problem(fill_factor=fill))
    equivalent = solver.solve(path_problem(hamiltonian=hamiltonian))

    tolerance: dict[str, Any] = {"rtol": 0.0, "atol": 1e-11}
    torch.testing.assert_close(rationed.value, equivalent.value, **tolerance)
    torch.testing.assert_close(rationed.density, equivalent.density, **tolerance)
    torch.testing.assert_close(
        rationed.order_rate, equivalent.order_rate / fill, **tolerance
    )


def node_arguments() -> dict[str, torch.Tensor]:
    """Return three nodes with their own demand path, fill factor and volatility."""
    times = TIME_GRID.times(dtype=torch.float64)
    return {
        "demand": torch.stack([0.3 + 0.2 * times, 0.5 + 0 * times, 0.7 - 0.2 * times]),
        "fill_factor": torch.tensor([[1.0], [0.8], [0.6]], dtype=torch.float64),
        "volatility": torch.tensor([0.4, 0.6, 0.8], dtype=torch.float64),
    }


@pytest.mark.parametrize(
    "options", [UNROLLED, {"tol": 1e-10}], ids=["unrolled", "converged"]
)
def test_independent_nodes_equal_separate_solves(options: dict[str, Any]) -> None:
    # Each node has its own Krylov space, step length and flag, so the nodes
    # solved together do not see each other.
    nodes = node_arguments()
    solver = NewtonSolver(**options)

    joint = solver.solve(
        path_problem(**nodes, initial_density=initial_density().expand(3, -1))
    )

    assert joint.value.shape == (3, TIME_GRID.size, GRID.size)
    assert joint.status.converged.shape == ()
    counts = []
    for node in range(3):
        alone = solver.solve(
            path_problem(
                **{name: tensor[node : node + 1] for name, tensor in nodes.items()}
            )
        )
        counts.append(int(alone.status.num_iterations))
        for name in FIELDS:
            torch.testing.assert_close(
                getattr(joint, name)[node],
                getattr(alone, name)[0],
                rtol=1e-12,
                atol=1e-12,
                msg=f"{name} of node {node}",
            )
    # The status of the scenario is that of its slowest node.
    assert int(joint.status.num_iterations) == max(counts)


def test_a_node_that_converges_first_is_frozen() -> None:
    # A node without coupling next to a coupled one: the first is solved by
    # the start, and the steps of the second must not move it.
    coupling = MeanTargetCouplingCost(
        torch.tensor([0.0, GAME["coupling_deviation_cost"]], dtype=torch.float64),
        GAME["mean_weight"],
        dtype=torch.float64,
    )
    problem = path_problem(
        coupling_cost=coupling, initial_density=initial_density().expand(2, -1)
    )

    joint = NewtonSolver(tol=1e-10).solve(problem)
    start = NewtonSolver(tol=1e-10).solve(game_problem(coupled=False))

    assert bool(joint.status.converged)
    assert int(joint.status.num_iterations) > 0
    assert int(start.status.num_iterations) == 0
    for name in FIELDS:
        torch.testing.assert_close(
            getattr(joint, name)[0],
            getattr(start, name)[0],
            rtol=0.0,
            atol=rounding_tolerance(torch.float64),
            msg=name,
        )


def test_batched_paths_equal_looped_solves() -> None:
    demand = torch.stack([demand_path(), 0.5 * demand_path()])
    fill = torch.stack(
        [fill_path(), torch.ones(1, TIME_GRID.size, dtype=torch.float64)]
    )
    solver = NewtonSolver(**UNROLLED)

    batched = solver.solve(path_problem(demand=demand, fill_factor=fill))

    assert batched.value.shape == (2, 1, TIME_GRID.size, GRID.size)
    for index in range(2):
        alone = solver.solve(
            path_problem(demand=demand[index], fill_factor=fill[index])
        )
        for name in FIELDS:
            torch.testing.assert_close(
                getattr(batched, name)[index],
                getattr(alone, name),
                rtol=1e-12,
                atol=1e-12,
                msg=name,
            )


def test_a_problem_with_a_network_is_rejected() -> None:
    problem = path_problem(
        network=SupplyNetwork([None, 0]),
        initial_density=initial_density().expand(2, -1),
    )

    with pytest.raises(ValueError, match="NewtonSolver solves independent nodes"):
        NewtonSolver().solve(problem)


def test_gauss_seidel_sweeps_run_newton_on_the_levels_of_a_network() -> None:
    # A chain of three nodes with a congestion cost, rationed by its
    # suppliers. The sweeps reach the same equilibrium with either node solver.
    nodes = torch.arange(3, dtype=torch.float64)
    grid = Grid(lower=-4.0, upper=8.0, size=31)
    points = grid.points(dtype=torch.float64)
    density = torch.exp(-0.5 * (points - 3.0) ** 2)

    def problem() -> FiniteHorizonProblem:
        return FiniteHorizonProblem(
            hamiltonian=OrderRateHamiltonian(
                1.0, 0.1 + 0.05 * nodes, 1.0 + 0.5 * nodes, dtype=torch.float64
            ),
            grid=grid,
            time_grid=TimeGrid(horizon=1.5, steps=4),
            demand=(0.4 + 0.3 * nodes).unsqueeze(-1),
            volatility=0.6 + 0.1 * nodes,
            initial_density=density / midpoint(density, spacing=grid.spacing),
            coupling_cost=MeanTargetCouplingCost(1.0, 0.5, dtype=torch.float64),
            network=SupplyNetwork([None, 0, 1]),
        )

    newton = GaussSeidelSolver(NewtonSolver(tol=1e-10), tol=1e-9).solve(problem())
    fixed_point = GaussSeidelSolver(
        FixedPointSolver(tol=1e-10, max_iter=200, newton_iterations=8), tol=1e-9
    ).solve(problem())

    assert bool(newton.status.converged)
    assert bool(fixed_point.status.converged)
    for name in FIELDS:
        torch.testing.assert_close(
            getattr(newton, name), getattr(fixed_point, name), rtol=0.0, atol=1e-7
        )


# Invariants.


def test_density_keeps_its_mass_and_sign_at_every_time() -> None:
    result = NewtonSolver(tol=1e-10).solve(game_problem(mean_weight=-1.0))

    mass = midpoint(result.density, spacing=GRID.spacing)
    torch.testing.assert_close(
        mass, torch.ones_like(mass), rtol=0.0, atol=rounding_tolerance(torch.float64)
    )
    assert bool((result.density >= 0).all())


@pytest.mark.parametrize("max_iter", [1, 2])
def test_every_iterate_satisfies_the_fokker_planck_equations(max_iter: int) -> None:
    # The density of an iterate is the FP sweep of its value, converged or
    # not, which is what eliminating the density means.
    problem = replace(CONGESTION, coupling=8.0).problem()

    result = NewtonSolver(max_iter=max_iter, tol=1e-12).solve(problem)

    assert not bool(result.status.converged)
    density = result.density[0]
    for index in range(problem.time_grid.steps):
        later = fokker_planck_step(
            density[index][None],
            result.value[0, index][None],
            hamiltonian=problem.hamiltonian,
            demand=problem.demand,
            diffusion=0.5 * problem.volatility**2,
            step_size=problem.time_grid.step_size,
            spacing=problem.grid.spacing,
        )
        torch.testing.assert_close(
            later[0],
            density[index + 1],
            rtol=0.0,
            atol=rounding_tolerance(torch.float64),
        )


def test_result_starts_at_the_initial_density_and_ends_at_the_terminal_cost() -> None:
    terminal = 0.1 * GRID.points(dtype=torch.float64) ** 2
    result = NewtonSolver(tol=1e-10).solve(game_problem(terminal_cost=terminal))

    assert torch.equal(result.density[0, 0], initial_density())
    assert torch.equal(result.value[0, -1], terminal)


def test_order_rate_is_that_of_the_central_difference() -> None:
    result = NewtonSolver(tol=1e-10).solve(game_problem())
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
    batched = NewtonSolver(tol=1e-10).solve(game_problem(mean_weight=weights))

    assert batched.value.shape == (3, 1, 11, GRID.size)
    counts = set()
    for scenario in range(3):
        single = NewtonSolver(tol=1e-10).solve(
            game_problem(mean_weight=float(weights[scenario]))
        )
        for name in FIELDS:
            torch.testing.assert_close(
                getattr(batched, name)[scenario],
                getattr(single, name),
                rtol=1e-12,
                atol=1e-12,
            )
        assert batched.status.num_iterations[scenario] == single.status.num_iterations
        counts.add(int(single.status.num_iterations))
    # The scenarios converge at different iterations, so freezing is tested.
    assert len(counts) > 1


def test_scenarios_of_a_batch_take_their_own_step_lengths() -> None:
    # A weak and a very strong congestion cost in one batch. The second
    # needs shortened steps, which must not slow the first.
    costs = [0.5, 32.0]
    group = [replace(CONGESTION, coupling=cost) for cost in costs]
    solver = NewtonSolver(tol=1e-10)

    batched = solver.solve(batched_problem(group))

    assert bool(batched.status.converged.all())
    for index, instance in enumerate(group):
        alone = solver.solve(instance.problem())
        assert int(batched.status.num_iterations[index]) == int(
            alone.status.num_iterations
        )
        torch.testing.assert_close(
            batched.density[index], alone.density, rtol=0.0, atol=1e-10
        )
    assert int(batched.status.num_iterations[1]) > int(batched.status.num_iterations[0])


def test_result_does_not_depend_on_check_interval() -> None:
    weights = torch.tensor([[-1.0], [1.0]], dtype=torch.float64)
    problem = game_problem(mean_weight=weights)

    every = NewtonSolver(tol=1e-10, check_interval=1).solve(problem)
    rarely = NewtonSolver(tol=1e-10, check_interval=7).solve(problem)

    for name in FIELDS:
        assert torch.equal(getattr(every, name), getattr(rarely, name))
    assert torch.equal(every.status.num_iterations, rarely.status.num_iterations)


def test_vmap_of_a_solve_equals_the_batched_solve() -> None:
    weights = torch.tensor([[-1.0], [1.0]], dtype=torch.float64)

    def solve(weight: torch.Tensor) -> torch.Tensor:
        density: torch.Tensor = (
            NewtonSolver(**UNROLLED).solve(game_problem(mean_weight=weight)).density
        )
        return density

    mapped = torch.func.vmap(solve)(weights)
    expected = NewtonSolver(**UNROLLED).solve(game_problem(mean_weight=weights)).density

    assert mapped.shape == expected.shape == (2, 1, 11, GRID.size)
    torch.testing.assert_close(mapped, expected, rtol=1e-12, atol=1e-12)


def test_an_unconverged_solve_is_reported_and_returned() -> None:
    result = NewtonSolver(max_iter=1, tol=1e-10).solve(game_problem())

    assert not bool(result.status.converged)
    assert int(result.status.num_iterations) == 1
    assert float(result.status.residual) > 1e-10
    assert bool(result.density.isfinite().all())


def test_each_iteration_lowers_the_residual() -> None:
    # The line search accepts a step only if it lowers the sum of the
    # squared equations. On this game the largest equation falls with it.
    problem = replace(CONGESTION, coupling=8.0).problem()

    residuals = [
        float(NewtonSolver(max_iter=count, tol=1e-12).solve(problem).status.residual)
        for count in range(1, 6)
    ]

    assert residuals == sorted(residuals, reverse=True)
    assert residuals[-1] < 1e-6 * residuals[0]


def test_solve_preserves_device_and_dtype(
    device: torch.device, dtype: torch.dtype
) -> None:
    problem = game_problem(dtype=dtype, device=device.type)
    tol = 1e-10 if dtype == torch.float64 else 1e-3

    result = NewtonSolver(tol=tol).solve(problem)

    assert bool(result.status.converged)
    for tensor in (result.value, result.density, result.order_rate):
        assert tensor.shape == (1, 11, GRID.size)
        assert tensor.device.type == device.type
        assert tensor.dtype == dtype
    assert result.status.residual.device.type == device.type
    assert result.status.residual.shape == ()


def test_half_precision_is_solved_in_float32(half_dtype: torch.dtype) -> None:
    half = game_problem().to(half_dtype)
    reference = game_problem().to(half_dtype).float()

    # The residual of a float32 solve stops near eps |u| / dt, about 1e-4.
    result = NewtonSolver(tol=1e-2).solve(half)
    expected = NewtonSolver(tol=1e-2).solve(reference)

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
        # A tolerance no residual reaches unrolls the iteration. One Newton
        # iteration in the start and two GMRES iterations leave the Newton
        # step inexact, so the gradient goes through the Krylov iteration
        # and the line search.
        result = NewtonSolver(
            max_iter=1, tol=1e-300, gmres_iterations=2, newton_iterations=1
        ).solve(problem)
        return result.value, result.density, result.order_rate

    # Every tensor input of the problem: the costs of the Hamiltonian, the
    # demand, the volatility, the coupling, the initial density and the
    # terminal cost.
    assert gradcheck(solve, inputs)
    assert gradgradcheck(solve, inputs)


def test_gradient_reaches_a_coefficient_given_as_a_parameter() -> None:
    demand = nn.Parameter(torch.tensor([[0.5]], dtype=torch.float64))
    problem = game_problem(demand=demand)

    result = NewtonSolver(tol=1e-10).solve(problem)
    result.density[..., -1, :].mul(GRID.points(dtype=torch.float64)).sum().backward()

    assert demand.grad is not None
    assert bool(demand.grad.isfinite().all())


def test_gradient_of_a_converged_solve_matches_finite_differences() -> None:
    # The mean inventory at the horizon as a function of the demand, through
    # an unrolled solve that has converged.
    grid = Grid(lower=-6.0, upper=8.0, size=29)
    points = grid.points(dtype=torch.float64)

    def mean(demand: torch.Tensor) -> torch.Tensor:
        problem = game_problem(
            grid=grid, time_grid=TimeGrid(horizon=1.0, steps=5), demand=demand
        )
        density = NewtonSolver(tol=1e-11).solve(problem).density
        return midpoint(points * density[0, -1], spacing=grid.spacing)

    demand = torch.tensor([[0.5]], dtype=torch.float64, requires_grad=True)
    (gradient,) = torch.autograd.grad(mean(demand), demand)
    step = 1e-5
    with torch.no_grad():
        difference = (mean(demand + step) - mean(demand - step)) / (2 * step)

    torch.testing.assert_close(gradient[0, 0], difference, rtol=1e-6, atol=0.0)


# Budgets.


def test_host_syncs_are_one_per_checkpoint(host_sync_counter: HostSyncCounter) -> None:
    problem = game_problem()

    with host_sync_counter() as every:
        result = NewtonSolver(tol=1e-10, check_interval=1).solve(problem)
    with host_sync_counter() as rarely:
        NewtonSolver(tol=1e-10, check_interval=3).solve(problem)
    with host_sync_counter() as never:
        NewtonSolver(max_iter=2, check_interval=5).solve(problem)

    # Measured 3 iterations: one read after each, or one after the third.
    iterations = int(result.status.num_iterations)
    assert iterations > 1
    assert every == ["__bool__"] * iterations
    assert rarely == ["__bool__"] * -(-iterations // 3)
    assert never == []


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype")
def test_solve_has_no_synchronising_operator_on_a_gpu() -> None:
    problem = game_problem(device="cuda")
    solver = NewtonSolver(max_iter=2, check_interval=5)
    solver.solve(problem)
    torch.cuda.synchronize()

    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        solver.solve(problem)
    finally:
        torch.cuda.set_sync_debug_mode(previous)


@pytest.mark.parametrize(
    ("scenarios", "steps", "gmres_iterations"),
    [(64, 10, 10), (16, 40, 10), (64, 10, 5)],
)
def test_peak_memory_of_a_solve_stays_within_the_krylov_basis_and_the_factors(
    scenarios: int, steps: int, gmres_iterations: int
) -> None:
    # Measured 41.5, 48.7 and 36.0 trajectories with 5, 7 and 5 reduction
    # levels (8 threads), and 30.2 without a level. The Krylov basis of
    # k + 1 vectors is copied once while a vector is added, the factors of
    # the linearisation are two trajectories per level and three more, and
    # the line search holds about 25 trajectories whatever k is, after the
    # factors are freed.
    problem = game_problem(
        grid=Grid(lower=-6.0, upper=8.0, size=201),
        time_grid=TimeGrid(horizon=1.0, steps=steps),
        mean_weight=torch.linspace(-1.0, 1.0, scenarios, dtype=torch.float64)[:, None],
    )
    solver = NewtonSolver(
        max_iter=1, tol=1e-300, check_interval=2, gmres_iterations=gmres_iterations
    )
    levels = _reduction_levels(problem.grid.size, scenarios, torch.device("cpu"))

    with MemoryRecorder() as memory:
        solver.solve(problem)

    trajectory = 8 * scenarios * (steps + 1) * problem.grid.size
    bound = max(2 * gmres_iterations + 12, 27) + 2 * levels + 4
    assert memory.max_memory_allocated <= bound * trajectory
    assert memory.memory_allocated == 0


def test_operation_count_per_iteration_is_fixed(
    operation_counter: OperationCounter,
) -> None:
    def count(problem: FiniteHorizonProblem, **options: int) -> int:
        with operation_counter() as operations:
            NewtonSolver(tol=1e-300, check_interval=5, **options).solve(problem)
        return len(operations)

    game = game_problem()
    counts = [count(game, max_iter=max_iter) for max_iter in (1, 2, 3)]
    krylov = [
        count(game, max_iter=1, gmres_iterations=iterations) for iterations in (1, 2, 3)
    ]
    uncoupled = [count(uncoupled_problem(), max_iter=max_iter) for max_iter in (1, 2)]

    # An iteration is a linearisation with the factorisation of its 10
    # matrices, ten GMRES iterations of two sweeps of 10 substitutions each,
    # the sweep of the step, an FP sweep on six step lengths and their
    # equations. Shapes fix the count. With a tridiagonal solve in every
    # sweep the three counts were 15066, 1298 and 1241: without a coupling
    # cost the factors serve one sweep only.
    assert counts[1] - counts[0] == OPERATIONS_PER_ITERATION
    assert counts[2] - counts[1] == OPERATIONS_PER_ITERATION
    assert krylov[1] - krylov[0] == OPERATIONS_PER_GMRES_ITERATION
    assert krylov[2] - krylov[1] == OPERATIONS_PER_GMRES_ITERATION
    assert uncoupled[1] - uncoupled[0] == OPERATIONS_PER_UNCOUPLED_ITERATION


# Options.


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"max_iter": 0}, ValueError, "max_iter"),
        ({"max_iter": 2.0}, TypeError, "max_iter"),
        ({"tol": 0.0}, ValueError, "tol"),
        ({"tol": float("nan")}, ValueError, "tol"),
        ({"tol": "small"}, TypeError, "tol"),
        ({"check_interval": 0}, ValueError, "check_interval"),
        ({"check_interval": True}, TypeError, "check_interval"),
        ({"gmres_iterations": 0}, ValueError, "gmres_iterations"),
        ({"gmres_iterations": 2.0}, TypeError, "gmres_iterations"),
        ({"newton_iterations": 0}, ValueError, "newton_iterations"),
        ({"newton_iterations": 2.0}, TypeError, "newton_iterations"),
    ],
)
def test_options_are_validated(
    options: dict[str, Any], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        NewtonSolver(**options)


def test_a_problem_of_another_type_is_rejected() -> None:
    with pytest.raises(TypeError, match="FiniteHorizonProblem"):
        NewtonSolver().solve(torch.zeros(3))  # type: ignore[arg-type]


def test_repr_shows_the_options() -> None:
    assert repr(NewtonSolver(max_iter=7, gmres_iterations=5)) == (
        "NewtonSolver(max_iter=7, tol=1e-08, check_interval=1, gmres_iterations=5, "
        "newton_iterations=4)"
    )
