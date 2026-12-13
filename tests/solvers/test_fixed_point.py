"""Tests for `meanflux.solvers.fixed_point`.

The reference is the Gaussian equilibrium of the mean-target
linear-quadratic game in `tests/oracles.py`. Most tests use a coarse grid
and few time steps, since every iteration is a sweep of the time grid.
"""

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
    TimeGrid,
)
from meanflux.numerics import fokker_planck_step, hjb_step, midpoint
from tests.fixture_types import HostSyncCounter, OperationCounter
from tests.instances import INSTANCES, MEAN_TARGET_GAME, Instance
from tests.oracles import linear_quadratic_equilibrium
from tests.strategies import EXAMPLES, instances, replay
from tests.tolerances import rounding_tolerance
from tools.cuda_graphs import as_if_captured, capture

GAME = MEAN_TARGET_GAME

GRID = Grid(lower=-6.0, upper=8.0, size=57)
TIME_GRID = TimeGrid(horizon=1.0, steps=10)

# Tensor operations of one iteration on the uncoupled problem of
# `uncoupled_problem`, pinned (see `test_operation_count_per_iteration_is_fixed`).
OPERATIONS_PER_ITERATION = 1734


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
    """Solve the game and return the errors against the closed form.

    The errors are those of the value and the order rate at time zero inside
    the bulk of the density, and of the mean and the variance over time.
    """
    grid = Grid(lower=-6.0, upper=8.0, size=size)
    points = grid.points(dtype=torch.float64)
    solution = linear_quadratic_equilibrium(horizon=1.0, steps=steps, **GAME)
    result = FixedPointSolver(tol=1e-10).solve(
        game_problem(grid=grid, time_grid=TimeGrid(horizon=1.0, steps=steps))
    )
    assert bool(result.status.converged)
    density = result.density[0]
    mean = midpoint(points * density, spacing=grid.spacing)
    variance = midpoint((points - mean[:, None]) ** 2 * density, spacing=grid.spacing)
    bulk = (points > -2.5) & (points < 4.0)
    curvature, slope = float(solution.curvature[0]), float(solution.slope[0])
    order_rate = -(curvature * points + slope) / GAME["ordering_cost"]
    return (
        float((result.value[0, 0] - solution.value(points)[0])[bulk].abs().max()),
        float((result.order_rate[0, 0] - order_rate)[bulk].abs().max()),
        float((mean - solution.mean).abs().max()),
        float((variance - solution.variance).abs().max()),
    )


def test_solution_converges_to_the_closed_form_at_first_order() -> None:
    coarse = errors(141, 25)
    fine = errors(281, 50)

    assert fine[0] < 0.05
    assert fine[2] < 8e-3
    assert fine[3] < 0.02
    for before, after in zip(coarse, fine, strict=True):
        assert 1.7 < before / after < 2.3


def test_returned_pair_solves_the_discrete_system() -> None:
    problem = game_problem()
    result = FixedPointSolver(tol=1e-11).solve(problem)
    value, density = result.value[0], result.density[0]
    coupling_cost = problem.coupling_cost
    assert coupling_cost is not None
    options: dict[str, Any] = {
        "hamiltonian": problem.hamiltonian,
        "demand": problem.demand,
        "diffusion": 0.5 * problem.volatility**2,
        "step_size": problem.time_grid.step_size,
        "spacing": GRID.spacing,
    }

    step = problem.time_grid.step_size
    for index in range(problem.time_grid.steps):
        # Achdou and Capuzzo-Dolcetta pair u^n with the coupling at m^(n+1).
        cost = problem.hamiltonian.running_cost(GRID) + coupling_cost(
            density[index + 1][None], grid=GRID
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
            [0.5],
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


def test_gradient_reaches_a_coefficient_given_as_a_parameter() -> None:
    demand = nn.Parameter(torch.tensor([0.5], dtype=torch.float64))
    problem = game_problem(demand=demand)

    result = FixedPointSolver(tol=1e-10).solve(problem)
    result.density[..., -1, :].mul(GRID.points(dtype=torch.float64)).sum().backward()

    assert demand.grad is not None
    assert bool(demand.grad.isfinite().all())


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


# A solve with a fixed number of iterations: the flags are never read.
UNROLLED: dict[str, Any] = {"max_iter": 2, "tol": 1e-300, "check_interval": 5}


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


@pytest.mark.gpu
@pytest.mark.parametrize(("scenarios", "steps"), [(64, 10), (16, 40)])
def test_peak_gpu_memory_of_a_solve_stays_within_twelve_trajectories(
    scenarios: int, steps: int
) -> None:
    # Measured 11.1 and 12.1 trajectories in total. The state of a solve is
    # two trajectories, and the residual over all time points adds the rest.
    grid = Grid(lower=-6.0, upper=8.0, size=201)
    problem = game_problem(
        grid=grid,
        time_grid=TimeGrid(horizon=1.0, steps=steps),
        device="cuda",
        mean_weight=torch.linspace(-1.0, 1.0, scenarios, device="cuda")[
            :, None
        ].double(),
    )
    solver = FixedPointSolver(**UNROLLED)
    solver.solve(problem)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()

    solver.solve(problem)

    trajectory = 8 * scenarios * (steps + 1) * grid.size
    assert torch.cuda.max_memory_allocated() - before <= 12.5 * trajectory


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
        "FixedPointSolver(relaxation=0.5, max_iter=7, tol=1e-08, check_interval=1, "
        "newton_iterations=4)"
    )
