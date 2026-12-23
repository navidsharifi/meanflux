"""Tests for `meanflux.solvers.newton`.

The references are the Gaussian equilibrium of the mean-target
linear-quadratic game in `tests/oracles.py`, the implicit steps of
`meanflux.numerics`, which the returned pair must satisfy one by one, and
the solution of `FixedPointSolver`, which solves the same discrete system.
A solve in chunks is compared with the solve of the whole batch, and a
solve that replays its iterations as a CUDA graph with the eager solve.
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

    whole = NewtonSolver(tol=1e-10).solve(problem)
    chunked = NewtonSolver(tol=1e-10, chunk_size=chunk_size).solve(problem)

    # The tridiagonal routines pick their reduction levels from the number
    # of systems, so the two agree to rounding.
    for name in FIELDS:
        expected = getattr(whole, name)
        assert getattr(chunked, name).shape == expected.shape == (2, 3, 1, 11, 57)
        torch.testing.assert_close(
            getattr(chunked, name),
            expected,
            rtol=0.0,
            atol=rounding_tolerance(torch.float64)
            * (1.0 + float(expected.abs().max())),
        )
    assert chunked.status.converged.shape == (2, 3)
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
        whole = NewtonSolver(tol=1e-10).solve(problem)
        chunked = NewtonSolver(tol=1e-10, chunk_size=chunk_size).solve(problem)

        for name in FIELDS:
            assert torch.equal(getattr(chunked, name), getattr(whole, name))
        assert torch.equal(chunked.status.residual, whole.status.residual)


def test_chunks_of_several_nodes_report_the_status_of_each_scenario() -> None:
    # Two scenarios of three nodes, one scenario per chunk. Inside a chunk
    # the status has one entry per node, and the result one per scenario.
    nodes = node_arguments()
    demand = torch.stack([nodes["demand"], 0.5 * nodes["demand"]])
    arguments = {**nodes, "demand": demand}
    initial = initial_density().expand(3, -1)

    whole = NewtonSolver(tol=1e-10).solve(
        path_problem(**arguments, initial_density=initial)
    )
    chunked = NewtonSolver(tol=1e-10, chunk_size=1).solve(
        path_problem(**arguments, initial_density=initial)
    )

    assert chunked.value.shape == (2, 3, TIME_GRID.size, GRID.size)
    assert chunked.status.converged.shape == (2,)
    assert bool(chunked.status.converged.all())
    assert torch.equal(chunked.status.num_iterations, whole.status.num_iterations)
    for name in FIELDS:
        torch.testing.assert_close(
            getattr(chunked, name), getattr(whole, name), rtol=1e-12, atol=1e-12
        )


def test_a_chunked_solve_leaves_the_problem_unchanged() -> None:
    problem = mixed_batch_problem()
    before = problem.state_dict(keep_vars=True)

    NewtonSolver(max_iter=2, chunk_size=4).solve(problem)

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
            NewtonSolver(**UNROLLED, chunk_size=3).solve(problem).density
        )
        return density

    mapped = torch.func.vmap(solve)(weights)
    expected = (
        NewtonSolver(**UNROLLED)
        .solve(game_problem(mean_weight=weights[:, None], demand=demands))
        .density
    )

    assert mapped.shape == expected.shape == (2, 4, 1, 11, GRID.size)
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


def test_gradients_of_a_chunked_solve_are_correct() -> None:
    # Two scenarios in chunks of one, batched in a coefficient of the
    # problem, one of its Hamiltonian and a function on the grid. The
    # derivatives of an unrolled solve are checked above, so one time step
    # and one GMRES iteration are enough for the slices and the outputs.
    grid = Grid(lower=-2.0, upper=2.0, size=5)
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
            time_grid=TimeGrid(horizon=0.25, steps=1),
            demand=demand,
            volatility=0.6,
            initial_density=density,
            terminal_cost=terminal_cost,
            coupling_cost=MeanTargetCouplingCost(2.0, 0.5, dtype=torch.float64),
        )
        result = NewtonSolver(
            max_iter=1,
            tol=1e-300,
            gmres_iterations=1,
            newton_iterations=1,
            chunk_size=1,
        ).solve(problem)
        return result.value, result.density, result.order_rate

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


# Starts from a guess of the density.


def nearby_density(**changes: Any) -> torch.Tensor:
    """Return the equilibrium density of the game with another demand."""
    return NewtonSolver(tol=1e-10).solve(game_problem(demand=0.6, **changes)).density


def test_a_solve_from_its_own_density_takes_no_iteration() -> None:
    problem = game_problem()
    cold = NewtonSolver(tol=1e-10).solve(problem)

    warm = NewtonSolver(tol=1e-10).solve(with_density_guess(problem, cold.density))

    assert int(cold.status.num_iterations) > 1
    assert int(warm.status.num_iterations) == 0
    assert bool(warm.status.converged)
    # The start is one HJB sweep at the guess and one FP sweep, the pair
    # that the solver returned, up to the residual it stopped at.
    for name in FIELDS:
        torch.testing.assert_close(
            getattr(warm, name), getattr(cold, name), rtol=0.0, atol=1e-10
        )
    assert_solves_the_discrete_system(
        problem, warm.value[0], warm.density[0], atol=1e-10
    )


def test_a_guess_next_to_the_equilibrium_saves_iterations_and_keeps_the_solution() -> (
    None
):
    # A strong herding coupling, so that the cold start is far away.
    problem = game_problem(mean_weight=1.0, coupling_deviation_cost=4.0)
    cold = NewtonSolver(tol=1e-10).solve(problem)
    guess = nearby_density(mean_weight=1.0, coupling_deviation_cost=4.0)

    warm = NewtonSolver(tol=1e-10).solve(with_density_guess(problem, guess))

    assert bool(cold.status.converged)
    assert bool(warm.status.converged)
    assert int(warm.status.num_iterations) < int(cold.status.num_iterations)
    for name in FIELDS:
        torch.testing.assert_close(
            getattr(warm, name), getattr(cold, name), rtol=0.0, atol=1e-9
        )


def test_a_game_without_coupling_does_not_read_the_guess() -> None:
    problem = uncoupled_problem()
    cold = NewtonSolver(tol=1e-10).solve(problem)
    guess = torch.full_like(cold.density, math.nan)

    warm = NewtonSolver(tol=1e-10).solve(with_density_guess(problem, guess))

    # The HJB equation reads the density through the coupling cost only.
    for name in FIELDS:
        assert torch.equal(getattr(warm, name), getattr(cold, name)), name
    assert int(warm.status.num_iterations) == 0


def test_the_first_time_point_of_a_guess_is_not_read() -> None:
    problem = game_problem()
    guess = nearby_density()
    unread = guess.clone()
    unread[..., 0, :] = math.nan
    solver = NewtonSolver(max_iter=2, tol=1e-300)

    expected = solver.solve(with_density_guess(problem, guess))
    result = solver.solve(with_density_guess(problem, unread))

    for name in FIELDS:
        assert torch.equal(getattr(result, name), getattr(expected, name)), name


def guessed_batch() -> tuple[FiniteHorizonProblem, torch.Tensor]:
    """Return the game for three mean weights and a guess for each of them."""
    weights = torch.tensor([[-1.0], [0.0], [1.0]], dtype=torch.float64)
    # The guess of each scenario is the equilibrium of another one.
    guess = nearby_density(mean_weight=weights).flip(0)
    return game_problem(mean_weight=weights), guess


def test_batched_guesses_equal_looped_solves() -> None:
    problem, guess = guessed_batch()
    solver = NewtonSolver(tol=1e-10)

    batched = solver.solve(with_density_guess(problem, guess))

    for scenario, weight in enumerate((-1.0, 0.0, 1.0)):
        single = solver.solve(
            with_density_guess(game_problem(mean_weight=weight), guess[scenario])
        )
        for name in FIELDS:
            expected = getattr(single, name)
            torch.testing.assert_close(
                getattr(batched, name)[scenario],
                expected,
                rtol=0.0,
                atol=rounding_tolerance(torch.float64)
                * (1.0 + float(expected.abs().max())),
            )
        assert batched.status.num_iterations[scenario] == single.status.num_iterations


@pytest.mark.parametrize("chunk_size", [1, 2])
def test_a_chunked_solve_takes_the_guess_of_each_chunk(chunk_size: int) -> None:
    problem, guess = guessed_batch()
    guessed = with_density_guess(problem, guess)

    whole = NewtonSolver(tol=1e-10).solve(guessed)
    chunked = NewtonSolver(tol=1e-10, chunk_size=chunk_size).solve(guessed)

    for name in FIELDS:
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
        result: torch.Tensor = NewtonSolver(**UNROLLED).solve(guessed).density
        return result

    mapped = torch.func.vmap(solve)(weights, guess)
    expected = (
        NewtonSolver(**UNROLLED).solve(with_density_guess(problem, guess)).density
    )

    torch.testing.assert_close(
        mapped, expected, rtol=0.0, atol=rounding_tolerance(torch.float64)
    )


def test_a_solve_from_a_guess_preserves_device_and_dtype(
    device: torch.device, dtype: torch.dtype
) -> None:
    problem = game_problem(dtype=dtype, device=device.type)
    tol = 1e-10 if dtype == torch.float64 else 1e-3
    cold = NewtonSolver(tol=tol).solve(problem)

    warm = NewtonSolver(tol=tol).solve(with_density_guess(problem, cold.density))

    assert bool(warm.status.converged)
    assert int(warm.status.num_iterations) == 0
    for tensor in (warm.value, warm.density, warm.order_rate):
        assert tensor.device.type == device.type
        assert tensor.dtype == dtype


def test_gradients_with_respect_to_the_guess_are_correct() -> None:
    grid = Grid(lower=-2.5, upper=2.5, size=6)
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
            time_grid=TimeGrid(horizon=0.5, steps=2),
            demand=demand,
            volatility=0.6,
            initial_density=density,
            coupling_cost=MeanTargetCouplingCost(2.0, 0.5, dtype=torch.float64),
            density_guess=guess,
        )
        # One inexact Newton step, so that the result still depends on the
        # start.
        result = NewtonSolver(
            max_iter=1, tol=1e-300, gmres_iterations=1, newton_iterations=1
        ).solve(problem)
        return result.value, result.density, result.order_rate

    assert gradcheck(solve, inputs)
    assert gradgradcheck(solve, inputs)
    value, _, _ = solve(*inputs)
    (gradient,) = torch.autograd.grad(value.sum(), inputs[0])
    assert bool((gradient[..., 0, :] == 0).all())
    assert float(gradient[..., 1:, :].abs().amax()) > 1e-6


def test_a_guess_adds_no_host_sync(host_sync_counter: HostSyncCounter) -> None:
    problem = game_problem()
    guess = nearby_density()

    with host_sync_counter() as cold:
        NewtonSolver(max_iter=2, tol=1e-300).solve(problem)
    with host_sync_counter() as warm:
        NewtonSolver(max_iter=2, tol=1e-300).solve(with_density_guess(problem, guess))
    with host_sync_counter() as never:
        NewtonSolver(max_iter=2, check_interval=5).solve(
            with_density_guess(problem, guess)
        )

    assert warm == cold == ["__bool__"] * 2
    assert never == []


def test_a_guess_does_not_raise_the_peak_memory_of_a_solve() -> None:
    problem = game_problem(
        grid=Grid(lower=-6.0, upper=8.0, size=201),
        time_grid=TimeGrid(horizon=1.0, steps=20),
        mean_weight=torch.linspace(-1.0, 1.0, 8, dtype=torch.float64)[:, None],
    )
    solver = NewtonSolver(max_iter=1, tol=1e-300, check_interval=2)
    guess = solver.solve(problem).density

    with MemoryRecorder() as cold:
        solver.solve(problem)
    with MemoryRecorder() as warm:
        solver.solve(with_density_guess(problem, guess))

    # The start copies the guess after the initial density and frees the
    # copy before the first iteration, where the peak is.
    assert warm.max_memory_allocated == cold.max_memory_allocated
    assert warm.memory_allocated == 0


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


def test_host_syncs_are_one_per_checkpoint_of_each_chunk(
    host_sync_counter: HostSyncCounter,
) -> None:
    weights = torch.linspace(-1.0, 0.8, 5, dtype=torch.float64)[:, None]
    problem = game_problem(mean_weight=weights)

    with host_sync_counter() as checked:
        result = NewtonSolver(tol=1e-10, chunk_size=2).solve(problem)
    with host_sync_counter() as never:
        NewtonSolver(max_iter=2, check_interval=5, chunk_size=2).solve(problem)

    # Three chunks, each read after every iteration until its slowest
    # scenario has converged.
    counts = result.status.num_iterations
    checkpoints = [int(counts[start : start + 2].max()) for start in (0, 2, 4)]
    assert bool(result.status.converged.all())
    assert len(set(checkpoints)) > 1
    assert checked == ["__bool__"] * sum(checkpoints)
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


@pytest.mark.parametrize(
    ("scenarios", "steps", "chunk_size", "gmres_iterations"),
    [(32, 10, 8, 10), (16, 20, 8, 10), (32, 10, 8, 5)],
)
def test_peak_memory_of_a_chunked_solve_stays_within_three_outputs_and_a_chunk(
    scenarios: int, steps: int, chunk_size: int, gmres_iterations: int
) -> None:
    # Measured 477.0, 445.7 and 433.0 trajectories of one scenario (8
    # threads): the three outputs of every scenario, and 47.6, 49.7 and 42.1
    # for each scenario of the chunk being solved, the peak of a solve of
    # that size, whose factors have eight reduction levels.
    problem = game_problem(
        grid=Grid(lower=-6.0, upper=8.0, size=201),
        time_grid=TimeGrid(horizon=1.0, steps=steps),
        mean_weight=torch.linspace(-1.0, 1.0, scenarios, dtype=torch.float64)[:, None],
    )
    solver = NewtonSolver(
        max_iter=1,
        tol=1e-300,
        check_interval=2,
        gmres_iterations=gmres_iterations,
        chunk_size=chunk_size,
    )
    levels = _reduction_levels(problem.grid.size, chunk_size, torch.device("cpu"))

    with MemoryRecorder() as memory:
        solver.solve(problem)

    trajectory = 8 * (steps + 1) * problem.grid.size
    chunk = max(2 * gmres_iterations + 12, 27) + 2 * levels + 4
    assert memory.max_memory_allocated <= (3 * scenarios + chunk * chunk_size) * (
        trajectory
    )
    assert memory.memory_allocated == 0


def test_operation_count_per_iteration_is_fixed(
    operation_counter: OperationCounter,
) -> None:
    def count(problem: FiniteHorizonProblem, **options: Any) -> int:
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


@pytest.mark.parametrize("scenarios", [2, 3, 4])
def test_each_chunk_costs_one_solve_and_three_copies(
    operation_counter: OperationCounter, scenarios: int
) -> None:
    def problem(count: int) -> FiniteHorizonProblem:
        weights = torch.linspace(-1.0, 1.0, count, dtype=torch.float64)[:, None]
        return game_problem(
            time_grid=TimeGrid(horizon=0.5, steps=3), mean_weight=weights
        )

    solver = NewtonSolver(max_iter=1, tol=1e-300, check_interval=5, chunk_size=1)
    single, batched = problem(1), problem(scenarios)
    with operation_counter() as alone:
        solver.solve(single)
    with operation_counter() as chunked:
        solver.solve(batched)

    # A copy of the value, the density and the order rate into the outputs
    # per chunk, and the allocation of the outputs and the concatenation of
    # the three fields of the status once.
    assert len(chunked) == scenarios * (len(alone) + 3) + 6


# Graph capture (`cuda_graph=True`, and a whole solve captured from outside).


def assert_equal_results(found: Any, expected: Any) -> None:
    """Assert that two results agree bit for bit, the status included."""
    for name in FIELDS:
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
        expected = NewtonSolver(**options).solve(problem)
    with operation_counter() as graph_operations:
        found = NewtonSolver(**options, cuda_graph=True).solve(problem)

    assert_equal_results(found, expected)
    assert graph_operations == eager_operations


@pytest.mark.gpu
def test_a_captured_solve_replays_the_eager_solve_on_new_data() -> None:
    problem = game_problem(device="cuda")
    solver = NewtonSolver(**UNROLLED)
    graph, captured = capture(lambda: solver.solve(problem))
    coupling = problem.coupling_cost
    assert isinstance(coupling, MeanTargetCouplingCost)

    coupling.mean_weight.fill_(-1.0)
    graph.replay()
    torch.cuda.synchronize()

    with as_if_captured():
        expected = solver.solve(problem)
    assert_equal_results(captured, expected)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("check_interval", "max_iter"),
    [(1, 50), (3, 50), (4, 10), (2, 3)],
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
        expected = NewtonSolver(**options).solve(problem)
        found = NewtonSolver(**options, cuda_graph=True).solve(problem)

    assert_equal_results(found, expected)


@pytest.mark.gpu
def test_a_graph_solve_from_a_guess_equals_the_eager_solve_bit_for_bit() -> None:
    problem = scenarios_problem("cuda")
    # The guess of each scenario is the equilibrium of another one, so the
    # solves need several blocks, and the second one is captured.
    guess = NewtonSolver(tol=1e-10).solve(problem).density.flip(0)
    guessed = with_density_guess(problem, guess)
    options: dict[str, Any] = {"tol": 1e-10, "check_interval": 1}

    with as_if_captured():
        expected = NewtonSolver(**options).solve(guessed)
        found = NewtonSolver(**options, cuda_graph=True).solve(guessed)

    assert int(expected.status.num_iterations.max()) > 2
    assert_equal_results(found, expected)


@pytest.mark.gpu
def test_a_graph_solve_differs_from_the_eager_solve_by_rounding_only() -> None:
    # 64 scenarios on 201 points, where a captured factorisation takes six
    # reduction levels and an eager one eight.
    weights = torch.linspace(-1.0, 0.8, 64, dtype=torch.float64, device="cuda")
    problem = game_problem(
        grid=Grid(lower=-6.0, upper=8.0, size=201),
        device="cuda",
        mean_weight=weights[:, None],
    )

    expected = NewtonSolver(tol=1e-10).solve(problem)
    found = NewtonSolver(tol=1e-10, cuda_graph=True).solve(problem)

    assert bool(found.status.converged.all())
    assert torch.equal(found.status.num_iterations, expected.status.num_iterations)
    for name in FIELDS:
        torch.testing.assert_close(
            getattr(found, name),
            getattr(expected, name),
            rtol=0.0,
            atol=rounding_tolerance(torch.float64)
            * (1.0 + float(getattr(expected, name).abs().max())),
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
    solver = NewtonSolver(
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
        demand = nn.Parameter(torch.tensor([[0.5]], dtype=torch.float64, device="cuda"))
        return game_problem(device="cuda", demand=demand)

    options: dict[str, Any] = {"tol": 1e-300, "max_iter": 3, "check_interval": 1}
    solver, graphed = NewtonSolver(**options), NewtonSolver(**options, cuda_graph=True)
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
    weights = torch.tensor([[-1.0], [1.0]], dtype=torch.float64, device="cuda")
    solver = NewtonSolver(tol=1e-300, max_iter=3, check_interval=1, cuda_graph=True)
    spy = GraphSpy(monkeypatch)

    def density(weight: torch.Tensor) -> torch.Tensor:
        return solver.solve(game_problem(device="cuda", mean_weight=weight)).density

    found = torch.func.vmap(density)(weights)

    assert spy.captures == 0
    eager = NewtonSolver(tol=1e-300, max_iter=3, check_interval=1)
    expected = eager.solve(game_problem(device="cuda", mean_weight=weights))
    torch.testing.assert_close(found, expected.density, rtol=1e-12, atol=1e-12)


@pytest.mark.gpu
def test_a_chunked_graph_solve_equals_the_chunked_eager_solve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    problem = scenarios_problem("cuda")
    options: dict[str, Any] = {"tol": 1e-10, "chunk_size": 2}

    with as_if_captured():
        expected = NewtonSolver(**options).solve(problem)
        spy = GraphSpy(monkeypatch)
        found = NewtonSolver(**options, cuda_graph=True).solve(problem)

    assert_equal_results(found, expected)
    # Five scenarios in chunks of two: each chunk captures its own graph.
    assert spy.captures == 3


@pytest.mark.gpu
def test_a_graph_solve_allocates_no_more_than_the_eager_solve() -> None:
    weights = torch.linspace(-1.0, 1.0, 64, dtype=torch.float64, device="cuda")
    problem = game_problem(
        grid=Grid(lower=-6.0, upper=8.0, size=201),
        device="cuda",
        mean_weight=weights[:, None],
    )
    options: dict[str, Any] = {"tol": 1e-300, "max_iter": 3, "check_interval": 1}
    peaks = []
    for cuda_graph in (False, True):
        solver = NewtonSolver(**options, cuda_graph=cuda_graph)
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        result = solver.solve(problem)
        torch.cuda.synchronize()
        peaks.append(torch.cuda.max_memory_allocated() - baseline)
        del result
        assert torch.cuda.memory_allocated() == baseline

    assert peaks[1] <= peaks[0]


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
    solver = NewtonSolver(tol=1e-10, validate=True)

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
    result = NewtonSolver(tol=1e-10).solve(truncated_problem())

    assert float(result.relative_boundary_density()[0, -1, 0]) == 1.0


def test_validate_is_silent_when_every_density_decays_inside_the_grid() -> None:
    result = NewtonSolver(tol=1e-10, validate=True).solve(game_problem())

    assert bool(result.status.converged)
    assert float(result.relative_boundary_density().max()) < 1e-10


def test_validate_reports_the_named_game_that_stays_at_the_upper_end() -> None:
    # Measured 0.8% of the peak at the upper end, where the initial density
    # of the game already has 0.7%.
    with pytest.warns(
        UserWarning, match=r"upper end of the grid \[-6.0, 8.0\]"
    ) as caught:
        result = NewtonSolver(tol=1e-9, validate=True).solve(UPPER_END.problem())

    assert len(caught) == 1
    assert bool(result.status.converged.all())
    ratios = result.relative_boundary_density()
    assert 1e-3 < float(ratios[..., 1].max()) < 1e-2
    assert float(ratios[..., 0].max()) < 1e-20


def test_validate_warns_once_per_end_for_one_truncated_node_among_several() -> None:
    problem = truncated_problem(torch.tensor([0.5, 2.0, 0.5], dtype=torch.float64))

    with pytest.warns(UserWarning, match="lower end") as caught:
        result = NewtonSolver(tol=1e-10, validate=True).solve(problem)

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
        NewtonSolver(**options).solve(problem)
    with host_sync_counter() as validated:
        NewtonSolver(**options, validate=True).solve(problem)

    # One read for the whole batch, also when it is solved in two chunks.
    assert validated == [*plain, "tolist"]


def test_validate_is_skipped_inside_vmap() -> None:
    solver = NewtonSolver(max_iter=1, tol=1e-300, check_interval=5, validate=True)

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
        NewtonSolver(max_iter=1, validate=True).solve(problem)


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
        ({"chunk_size": 0}, ValueError, "chunk_size"),
        ({"chunk_size": 2.0}, TypeError, "chunk_size"),
        ({"cuda_graph": 1}, TypeError, "cuda_graph"),
        ({"validate": 1}, TypeError, "validate"),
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
        "newton_iterations=4, chunk_size=None, cuda_graph=False, validate=False)"
    )
    assert repr(NewtonSolver(chunk_size=64, cuda_graph=True, validate=True)).endswith(
        "chunk_size=64, cuda_graph=True, validate=True)"
    )
