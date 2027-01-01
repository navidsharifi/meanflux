"""Tests for `meanflux.solvers.ergodic`.

The reference is the discrete ergodic system, assembled here with dense
matrices from the operators of `meanflux.numerics`, together with the
invariants of the stationary density: mass one, a nonnegative sign and a
relative value of mean zero. On the mean-target linear-quadratic game the
solution converges at first order to the closed form of `tests/oracles.py`,
whose stationary density is that of an Ornstein-Uhlenbeck process. The
solution is also the long-time limit of the finite-horizon game that
`meanflux.FixedPointSolver` solves on the same grid. Several nodes are
independent games, checked against their separate solves, and the stockout
probability of the order-rate game is checked against the critical ratio of
the newsvendor model.
"""

import itertools
import math
from dataclasses import replace
from operator import attrgetter
from typing import Any, Literal

import pytest
import torch
from hypothesis import given, settings
from torch import nn
from torch.autograd import gradcheck, gradgradcheck

from meanflux import (
    ContinuationSolver,
    ErgodicProblem,
    ErgodicResult,
    ErgodicSolver,
    FiniteHorizonProblem,
    FixedPointSolver,
    Grid,
    LinearQuadraticHamiltonian,
    LocalCouplingCost,
    MeanTargetCouplingCost,
    OrderRateHamiltonian,
    SupplyNetwork,
)
from meanflux.numerics import (
    lower_partial_moment,
    midpoint,
    one_sided_differences,
    upwind_generator,
)
from meanflux.solvers import ergodic
from meanflux.solvers._line_search import armijo_index
from tests.fixture_types import HostSyncCounter, OperationCounter
from tests.instances import (
    CONGESTION,
    ERGODIC_MEAN_TARGET_GAME,
    HERDING_WITHOUT_DEMAND,
    INSTANCES,
    LOW_VOLATILITY_CONGESTION,
    MEAN_TARGET,
    SATURATING_TARGET_GAME,
    TRANSPORT_DOMINATED,
    UPPER_END,
    Instance,
    newsvendor_problem,
    rebuilt,
    saturating_target_problem,
    with_density_guess,
)
from tests.oracles import (
    ErgodicLinearQuadraticEquilibrium,
    ergodic_linear_quadratic_equilibrium,
    gaussian_density,
    newsvendor_stockout_probability,
    saturating_target_equilibria,
)
from tests.strategies import EXAMPLES, instances
from tests.tolerances import rounding_tolerance
from tools.cuda_graphs import GraphSpy, as_if_captured

# Tensor operations of one iteration of each stage on the uncoupled game of
# `uncoupled_problem`, pinned (see
# `test_operation_count_per_iteration_is_fixed`): 232 for a Newton iteration
# of the HJB stage, 251 for one of the coupled stage, and 210 for a policy
# iteration.
OPERATIONS_PER_ITERATION = 693

# Newton iterations of the HJB stage on the uncoupled game, with the
# coupled stage converged at its start.
HJB_ITERATIONS = 12

# On the herding game without demand, Newton's method of the HJB stage
# takes this many iterations, and policy iteration this many to 1e-9, after
# Newton's method on the coupled equations has used its budget.
HERDING_HJB_ITERATIONS = 7
POLICY_ITERATIONS = 12

# The congestion cost of `strong_congestion_problem` at which five line
# searches of Newton's method have failed after 8 iterations. Policy
# iteration diverges there, and Newton's method converges in 23 iterations.
# The counts are the same for relative changes of the cost up to 1e-8.
RECOVERING_COST = 30.0
RECOVERING_HANDOVER = 8
RECOVERING_ITERATIONS = 23
STRONG_HJB_ITERATIONS = 12

# A solve with a fixed number of iterations: the flags are never read.
UNROLLED: dict[str, Any] = {"max_iter": 2, "tol": 1e-300, "check_interval": 5}

# Largest equation of the solutions of the tests, solved to 1e-11.
SOLVED = 1e-9

# Weights of the mean in the coupling of the closed-form tests: monotone,
# the reference game, and herding.
MEAN_WEIGHTS = (-1.0, 0.5, 1.0)

# Horizons of the long-time limit, at the time step 1. The implicit HJB step
# needs 8 Newton iterations at this step, since the default of 4 leaves a
# residual of 2e-6 and the fixed-point iteration stalls there.
HORIZONS = (4.0, 8.0, 16.0)
LONG_HORIZON_SOLVER: dict[str, Any] = {
    "relaxation": 0.3,
    "acceleration": "aitken",
    "tol": 1e-9,
    "max_iter": 200,
    "newton_iterations": 8,
}


def congestion_problem(
    congestion_cost: torch.Tensor | float = 2.0,
    *,
    dtype: torch.dtype = torch.float64,
    device: str = "cpu",
) -> ErgodicProblem:
    """Return the stationary congestion game with the given congestion cost."""
    options: dict[str, Any] = {"dtype": dtype, "device": device}
    problem = CONGESTION.ergodic_problem(**options)
    return ErgodicProblem(
        hamiltonian=problem.hamiltonian,
        grid=problem.grid,
        demand=problem.demand,
        volatility=problem.volatility,
        coupling_cost=LocalCouplingCost(congestion_cost, **options),
    )


def strong_congestion_problem(
    congestion_cost: torch.Tensor | float, device: str = "cpu"
) -> ErgodicProblem:
    """Return the congestion game on 41 points with the given congestion cost."""
    options: dict[str, Any] = {"dtype": torch.float64, "device": device}
    problem = replace(CONGESTION, size=41).ergodic_problem(**options)
    return ErgodicProblem(
        hamiltonian=problem.hamiltonian,
        grid=problem.grid,
        demand=problem.demand,
        volatility=problem.volatility,
        coupling_cost=LocalCouplingCost(congestion_cost, **options),
    )


def herding_problem(
    mean_weight: torch.Tensor | float = 1.0,
    deviation_cost: torch.Tensor | float = 1.0,
) -> ErgodicProblem:
    """Return the herding game without demand with the given mean-target coupling."""
    problem = HERDING_WITHOUT_DEMAND.ergodic_problem()
    return ErgodicProblem(
        hamiltonian=problem.hamiltonian,
        grid=problem.grid,
        demand=problem.demand,
        volatility=problem.volatility,
        coupling_cost=MeanTargetCouplingCost(
            deviation_cost, mean_weight, dtype=torch.float64
        ),
    )


def uncoupled_problem(device: str = "cpu") -> ErgodicProblem:
    """Return the stationary control problem of the congestion game."""
    return replace(CONGESTION, coupling=None).ergodic_problem(device=device)


def dense(
    lower: torch.Tensor, diagonal: torch.Tensor, upper: torch.Tensor
) -> torch.Tensor:
    """Return the dense matrix with the given three diagonals."""
    return (
        torch.diag_embed(diagonal)
        + torch.diag_embed(upper[..., :-1], offset=1)
        + torch.diag_embed(lower[..., 1:], offset=-1)
    )


def equations(
    problem: ErgodicProblem, result: ErgodicResult
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the HJB and FP equations of the discrete system at the result."""
    grid = problem.grid
    spacing = grid.spacing
    value, density = result.value, result.density
    diffusion = (0.5 * problem.volatility**2).unsqueeze(-1)
    forward, backward = one_sided_differences(value, spacing=spacing)
    numerical, upward, downward = problem.hamiltonian.numerical_hamiltonian_and_drifts(
        forward, backward, problem.demand, problem.fill_factor
    )
    cost = problem.hamiltonian.running_cost(grid)
    if problem.coupling_cost is not None:
        cost = cost + problem.coupling_cost(density, grid=grid)
    hjb = (
        result.ergodic_constant.unsqueeze(-1)
        - diffusion * (forward - backward) / spacing
        + numerical
        - cost
    )
    generator = dense(*upwind_generator(upward, downward, diffusion, spacing=spacing))
    fokker_planck = (generator.mT @ density.unsqueeze(-1)).squeeze(-1)
    return hjb, fokker_planck


def assert_stationary_density(
    problem: ErgodicProblem, result: ErgodicResult, dtype: torch.dtype
) -> None:
    """Check the mass, the sign and the normalisation of the result."""
    spacing = problem.grid.spacing
    tolerance = rounding_tolerance(dtype)
    mass = midpoint(result.density, spacing=spacing)
    torch.testing.assert_close(mass, torch.ones_like(mass), rtol=0.0, atol=tolerance)
    assert bool((result.density >= -tolerance).all())
    # The value is relative, and its sum rounds with its largest entries.
    scale = spacing * result.value.abs().sum(dim=-1)
    assert bool(((spacing * result.value.sum(dim=-1)).abs() <= tolerance * scale).all())


# The discrete system and the invariants.


@pytest.mark.parametrize("instance", INSTANCES, ids=lambda item: item.name)
def test_solution_solves_the_discrete_system(instance: Instance) -> None:
    problem = instance.ergodic_problem()

    result = ErgodicSolver(tol=1e-11).solve(problem)

    assert bool(result.status.converged)
    hjb, fokker_planck = equations(problem, result)
    assert float(hjb.abs().max()) <= SOLVED
    assert float(fokker_planck.abs().max()) <= SOLVED
    assert_stationary_density(problem, result, torch.float64)


@pytest.mark.parametrize(
    "instance", LOW_VOLATILITY_CONGESTION, ids=lambda item: item.name
)
def test_volatility_continuation_solves_strong_congestion(
    instance: Instance, device: torch.device
) -> None:
    # At the target volatility the uniform start can leave Newton's method
    # and policy iteration outside the basin of the equilibrium (issue #59).
    volatility = torch.tensor(
        [1.0, 0.7, 0.5, 0.35, 0.25, 0.2, 0.18, instance.volatility],
        dtype=torch.float64,
        device=device,
    )
    problem = rebuilt(
        instance.ergodic_problem(device=str(device)), volatility=volatility[:, None]
    )
    solver = ErgodicSolver()
    forward = ContinuationSolver(solver).solve(problem)
    assert bool(forward.status.converged.all())
    backward = ContinuationSolver(solver, reverse=True).solve(
        with_density_guess(problem, forward.density[-1])
    )
    assert bool(backward.status.converged.all())
    for result in (forward, backward):
        hjb, fokker_planck = equations(problem, result)
        assert float(hjb.abs().max()) <= solver.tol
        assert float(fokker_planck.abs().max()) <= solver.tol
        assert_stationary_density(problem, result, torch.float64)
    torch.testing.assert_close(
        forward.density, backward.density, rtol=0.0, atol=solver.tol
    )


def closed_form_errors(size: int) -> list[dict[str, float]]:
    """Solve the mean-target game for every weight at once, return the errors."""
    game = replace(MEAN_TARGET, size=size)
    base = game.ergodic_problem()
    weights = torch.tensor(MEAN_WEIGHTS, dtype=torch.float64).unsqueeze(-1)
    problem = ErgodicProblem(
        hamiltonian=base.hamiltonian,
        grid=base.grid,
        demand=base.demand,
        volatility=base.volatility,
        coupling_cost=MeanTargetCouplingCost(
            ERGODIC_MEAN_TARGET_GAME["coupling_deviation_cost"],
            weights,
            dtype=torch.float64,
        ),
    )

    result = ErgodicSolver(tol=1e-11).solve(problem)

    assert bool(result.status.converged.all())
    points = game.grid.points(dtype=torch.float64)
    return [
        ergodic_linear_quadratic_equilibrium(
            **{**ERGODIC_MEAN_TARGET_GAME, "mean_weight": weight}
        ).errors(
            result.value[index, 0],
            result.density[index, 0],
            result.order_rate[index, 0],
            result.ergodic_constant[index, 0],
            points=points,
            spacing=game.grid.spacing,
        )
        for index, weight in enumerate(MEAN_WEIGHTS)
    ]


def test_solution_converges_to_the_ornstein_uhlenbeck_equilibrium_at_first_order() -> (
    None
):
    coarse, fine = closed_form_errors(101), closed_form_errors(201)

    for before, after in zip(coarse, fine, strict=True):
        assert after["density"] < 0.04
        assert after["ergodic_constant"] < 0.03
        for name in ("value", "order_rate", "ergodic_constant", "variance", "density"):
            assert 1.7 < before[name] / after[name] < 2.3
        # The mean converges faster than first order, about fourth order at
        # theta = -1, and to rounding at theta = 1/2, where the grid is
        # symmetric about the mean.
        assert before["mean"] < 1e-3
        assert after["mean"] < 1e-4


# The couplings drawn are monotone, where the equilibrium is unique. On a
# herding coupling Newton's method can stop at a local minimum of the
# residual (D186), so herding is tested on the named games. The default
# tolerance stays above the rounding floor of the residual, at most 4e-10
# in 2000 draws.
@settings(max_examples=EXAMPLES)
@given(instance=instances())
def test_random_games_reach_a_stationary_density(instance: Instance) -> None:
    problem = instance.ergodic_problem()

    result = ErgodicSolver().solve(problem)

    assert bool(result.status.converged)
    assert_stationary_density(problem, result, torch.float64)


# Newton's method and policy iteration.


def test_policy_iteration_solves_a_herding_game_that_stops_newton() -> None:
    problem = HERDING_WITHOUT_DEMAND.ergodic_problem()
    solver = ErgodicSolver(max_iter=20, tol=1e-9)

    result = solver.solve(problem)

    assert bool(result.status.converged)
    assert int(result.status.num_iterations) == solver.max_iter + POLICY_ITERATIONS
    hjb, fokker_planck = equations(problem, result)
    assert float(hjb.abs().max()) <= 1e-9
    assert float(fokker_planck.abs().max()) <= 1e-9
    assert_stationary_density(problem, result, torch.float64)


def test_a_game_that_no_stage_solves_is_reported_with_its_residual() -> None:
    problem = HERDING_WITHOUT_DEMAND.ergodic_problem()
    solver = ErgodicSolver(max_iter=POLICY_ITERATIONS - 2, tol=1e-9)

    result = solver.solve(problem)

    assert not bool(result.status.converged)
    assert int(result.status.num_iterations) == 2 * solver.max_iter
    # The residual is that of the returned iterate, which solves no equation.
    hjb, _ = equations(problem, result)
    assert float(result.status.residual) > 1.0
    torch.testing.assert_close(
        result.status.residual, hjb.abs().amax(dim=(-2, -1)), rtol=1e-12, atol=0.0
    )
    assert_stationary_density(problem, result, torch.float64)


def test_each_scenario_of_a_batch_is_solved_by_its_own_stage() -> None:
    # A monotone coupling, which Newton's method solves, next to two herding
    # ones, which it hands to policy iteration.
    weights = torch.tensor([[-1.0], [0.5], [1.0]], dtype=torch.float64)
    solver = ErgodicSolver(max_iter=30, tol=1e-11)

    batched = solver.solve(herding_problem(weights))

    assert bool(batched.status.converged.all())
    by_policy_iteration = batched.status.num_iterations > solver.max_iter
    assert by_policy_iteration.tolist() == [False, True, True]
    for index, weight in enumerate(weights):
        alone = solver.solve(herding_problem(weight))
        for name in ("value", "density", "order_rate", "ergodic_constant"):
            torch.testing.assert_close(
                getattr(batched, name)[index],
                getattr(alone, name),
                rtol=0.0,
                atol=rounding_tolerance(torch.float64),
            )
        assert int(batched.status.num_iterations[index]) == int(
            alone.status.num_iterations
        )


def test_vmap_of_a_solve_with_policy_iteration_equals_the_batched_solve() -> None:
    weights = torch.tensor([[-1.0], [0.5], [1.0]], dtype=torch.float64)
    solver = ErgodicSolver(max_iter=30, tol=1e-11)

    def solve(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        result = solver.solve(herding_problem(weight))
        return result.density, result.ergodic_constant

    density, constant = torch.func.vmap(solve)(weights)
    batched = solver.solve(herding_problem(weights))

    tolerance = rounding_tolerance(torch.float64)
    torch.testing.assert_close(density, batched.density, rtol=0.0, atol=tolerance)
    torch.testing.assert_close(
        constant, batched.ergodic_constant, rtol=0.0, atol=tolerance
    )


def test_result_of_policy_iteration_does_not_depend_on_check_interval() -> None:
    weights = torch.tensor([[-1.0], [1.0]], dtype=torch.float64)
    problem = herding_problem(weights)

    every = ErgodicSolver(max_iter=30, tol=1e-11, check_interval=1).solve(problem)
    rarely = ErgodicSolver(max_iter=30, tol=1e-11, check_interval=4).solve(problem)
    never = ErgodicSolver(max_iter=30, tol=1e-11, check_interval=31).solve(problem)

    for other in (rarely, never):
        for name in ("value", "density", "order_rate", "ergodic_constant"):
            assert torch.equal(getattr(every, name), getattr(other, name))
        assert torch.equal(every.status.num_iterations, other.status.num_iterations)


# The handover from Newton's method to policy iteration.


def test_a_game_that_stalls_after_a_fold_is_handed_over_early() -> None:
    # The lowest equilibrium has disappeared at the target 3, and Newton's
    # method started from it at 2.75 cycles at a local minimum of the merit.
    (lowest, *_) = saturating_target_equilibria(target=2.75, **SATURATING_TARGET_GAME)
    problem = saturating_target_problem(
        3.0, size=161, density_guess=guess_around(lowest.mean, 161)
    )

    results = [
        ErgodicSolver(max_iter=max_iter, tol=1e-11).solve(problem)
        for max_iter in (20, 100, 200)
    ]

    for result in results:
        assert bool(result.status.converged)
        assert int(result.status.num_iterations) < 40
        assert_equal_results(result, results[0])


@pytest.mark.parametrize("check_interval", [1, 3])
@pytest.mark.parametrize(
    ("max_iter", "converged"),
    # The budget ends at the handover, before Newton's method recovers, at
    # the iteration at which it converges, and long after it.
    [
        (RECOVERING_HANDOVER, False),
        (RECOVERING_ITERATIONS - 1, False),
        (RECOVERING_ITERATIONS, True),
        (60, True),
    ],
)
def test_newtons_method_resumes_when_policy_iteration_does_not_converge(
    max_iter: int, converged: bool, check_interval: int
) -> None:
    problem = strong_congestion_problem(RECOVERING_COST)
    options: dict[str, Any] = {"max_iter": max_iter, "tol": 1e-10}

    result = ErgodicSolver(**options, check_interval=check_interval).solve(problem)
    # Without a host read Newton's method is never interrupted.
    uninterrupted = ErgodicSolver(**options, check_interval=max_iter + 1).solve(problem)

    assert bool(result.status.converged) == converged
    # Policy iteration has used its budget in between.
    assert int(result.status.num_iterations) == max_iter + min(
        max_iter, RECOVERING_ITERATIONS
    )
    assert_equal_results(result, uninterrupted)


def test_games_that_recover_batch_like_scenarios() -> None:
    # The first game starts at its solution. Newton's method solves the
    # second one without a stall, and the third after policy iteration has
    # failed.
    costs = torch.tensor([[0.0], [2.0], [RECOVERING_COST]], dtype=torch.float64)
    solver = ErgodicSolver(max_iter=60, tol=1e-11)

    batched = solver.solve(strong_congestion_problem(costs))
    density, constant = torch.func.vmap(
        lambda cost: attrgetter("density", "ergodic_constant")(
            solver.solve(strong_congestion_problem(cost))
        )
    )(costs)

    assert bool(batched.status.converged.all())
    tolerance = rounding_tolerance(torch.float64)
    torch.testing.assert_close(density, batched.density, rtol=0.0, atol=tolerance)
    torch.testing.assert_close(
        constant, batched.ergodic_constant, rtol=0.0, atol=tolerance
    )
    counts = batched.status.num_iterations.tolist()
    assert counts[0] == 0
    assert 0 < counts[1] < solver.max_iter < counts[2]
    for index, cost in enumerate(costs):
        alone = solver.solve(strong_congestion_problem(cost))
        assert int(alone.status.num_iterations) == counts[index]
        for name in RESULT_FIELDS:
            torch.testing.assert_close(
                getattr(batched, name)[index],
                getattr(alone, name),
                rtol=0.0,
                atol=tolerance,
            )


def test_a_converged_game_counts_no_failed_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Every line search reports a failure here. The first game converges
    # before the fifth iteration and stays with Newton's method, although
    # the second one keeps the batch running until it is handed over.
    def failing(*args: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        index, found = armijo_index(*args)
        return index, torch.zeros_like(found)

    solver = ErgodicSolver(max_iter=60, tol=1e-10)
    weak = solver.solve(strong_congestion_problem(torch.tensor([0.5]).double()))
    monkeypatch.setattr(ergodic, "armijo_index", failing)
    costs = torch.tensor([[0.5], [RECOVERING_COST]], dtype=torch.float64)

    batched = solver.solve(strong_congestion_problem(costs))

    assert 0 < int(weak.status.num_iterations) < 5
    assert int(batched.status.num_iterations[0]) == int(weak.status.num_iterations)
    assert int(batched.status.num_iterations[1]) > solver.max_iter


def test_a_game_that_both_methods_solve_is_solved_by_policy_iteration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Handed over at the first failed line search, some of these games would
    # also be solved by Newton's method, which keeps running while another
    # game of the batch needs it. The result must not depend on that.
    monkeypatch.setattr(ergodic, "_FAILED_SEARCHES", 1)
    targets = torch.linspace(-4.0, 4.0, 25, dtype=torch.float64)[:, None]
    problem = saturating_target_problem(targets, size=41)
    options: dict[str, Any] = {"max_iter": 40, "tol": 1e-10}

    every = ErgodicSolver(**options).solve(problem)
    never = ErgodicSolver(**options, check_interval=41).solve(problem)

    assert bool(every.status.converged.all())
    assert_equal_results(every, never)
    for index, target in enumerate(targets):
        alone = ErgodicSolver(**options).solve(
            saturating_target_problem(target, size=41)
        )
        assert int(alone.status.num_iterations) == int(
            every.status.num_iterations[index]
        )
        torch.testing.assert_close(
            every.density[index],
            alone.density,
            rtol=0.0,
            atol=rounding_tolerance(torch.float64),
        )


@pytest.mark.parametrize(
    "instance",
    [instance for instance in INSTANCES if instance.coupling is None],
    ids=lambda item: item.name,
)
def test_a_game_without_coupling_is_solved_by_the_start(instance: Instance) -> None:
    result = ErgodicSolver(tol=1e-11).solve(instance.ergodic_problem())

    assert bool(result.status.converged)
    assert int(result.status.num_iterations) == 0


# The bordered tridiagonal solve of the HJB stage holds the step at the mode
# of the stationary density. The mode is in the interior of the grid in the
# first game and near its upper end in the second one, about 390 points from
# the first point, where the reduced matrix of that point is ill-conditioned.
# The third game is the 81-point control for the finer grids of issue #59.
@pytest.mark.parametrize(
    "instance",
    [
        replace(CONGESTION, coupling=None, size=401),
        replace(UPPER_END, coupling=None, volatility=0.1, size=401),
        replace(TRANSPORT_DOMINATED, size=81),
    ],
    ids=lambda item: item.name,
)
def test_the_start_solves_a_game_without_coupling_on_a_fine_grid(
    instance: Instance,
) -> None:
    problem = instance.ergodic_problem()

    result = ErgodicSolver(tol=1e-9).solve(problem)

    assert bool(result.status.converged)
    assert int(result.status.num_iterations) == 0
    hjb, fokker_planck = equations(problem, result)
    assert float(hjb.abs().max()) <= 1e-9
    assert float(fokker_planck.abs().max()) <= 1e-9
    assert_stationary_density(problem, result, torch.float64)


def test_local_coupling_of_zero_cost_gives_the_uncoupled_solution() -> None:
    free = ErgodicSolver(tol=1e-12).solve(uncoupled_problem())
    zero = ErgodicSolver(tol=1e-12).solve(congestion_problem(0.0))

    for name in ("value", "density", "order_rate", "ergodic_constant"):
        torch.testing.assert_close(
            getattr(zero, name), getattr(free, name), rtol=0.0, atol=1e-10
        )


def test_congestion_spreads_the_density_and_raises_the_long_run_cost() -> None:
    costs = torch.tensor([[0.0], [1.0], [2.0], [8.0]], dtype=torch.float64)
    problem = congestion_problem(costs)
    points = problem.grid.points(dtype=torch.float64)
    spacing = problem.grid.spacing

    result = ErgodicSolver(tol=1e-11).solve(problem)

    assert bool(result.status.converged.all())
    density = result.density[:, 0]
    mean = spacing * (density * points).sum(dim=-1, keepdim=True)
    variance = spacing * (density * (points - mean) ** 2).sum(dim=-1)
    peak = density.amax(dim=-1)
    constant = result.ergodic_constant[:, 0]
    assert bool((variance[1:] > variance[:-1]).all())
    assert bool((peak[1:] < peak[:-1]).all())
    assert bool((constant[1:] > constant[:-1]).all())


def test_herding_and_monotone_couplings_of_the_mean_converge() -> None:
    weights = torch.tensor([[-2.0], [0.0], [0.5], [1.0]], dtype=torch.float64)
    game = next(item for item in INSTANCES if item.name == "mean_target")
    base = game.ergodic_problem()
    problem = ErgodicProblem(
        hamiltonian=base.hamiltonian,
        grid=base.grid,
        demand=base.demand,
        volatility=base.volatility,
        coupling_cost=MeanTargetCouplingCost(2.0, weights, dtype=torch.float64),
    )

    result = ErgodicSolver(tol=1e-11).solve(problem)

    assert bool(result.status.converged.all())
    hjb, fokker_planck = equations(problem, result)
    assert float(hjb.abs().max()) <= SOLVED
    assert float(fokker_planck.abs().max()) <= SOLVED


def test_order_rate_is_that_of_the_central_difference() -> None:
    problem = congestion_problem()
    result = ErgodicSolver(tol=1e-11).solve(problem)
    forward, backward = one_sided_differences(
        result.value, spacing=problem.grid.spacing
    )

    expected = problem.hamiltonian.order_rate(0.5 * (forward + backward))

    torch.testing.assert_close(result.order_rate, expected, rtol=0.0, atol=0.0)


# The long-time limit of the finite-horizon game.


def stationary_start(game: Instance, stationary: ErgodicResult) -> FiniteHorizonProblem:
    """Return the game that starts at the stationary density and ends at its value."""
    problem = game.problem()
    return FiniteHorizonProblem(
        hamiltonian=problem.hamiltonian,
        grid=problem.grid,
        time_grid=problem.time_grid,
        demand=problem.demand,
        volatility=problem.volatility,
        initial_density=stationary.density,
        terminal_cost=stationary.value,
        coupling_cost=problem.coupling_cost,
    )


# The implicit Euler step has the stationary points of the ergodic system for
# every time step, and the rows of the generator sum to zero, so the value
# grows by exactly lambda per unit time and the density stays put.
@pytest.mark.parametrize("instance", INSTANCES, ids=lambda item: item.name)
def test_the_ergodic_solution_solves_the_finite_horizon_scheme(
    instance: Instance,
) -> None:
    game = replace(instance, horizon=3.0, steps=6)
    stationary = ErgodicSolver(tol=1e-11).solve(game.ergodic_problem())
    times = game.time_grid.times(dtype=torch.float64)
    growth = (
        stationary.ergodic_constant[..., None, None] * (game.horizon - times)[:, None]
    )

    result = FixedPointSolver(tol=SOLVED).solve(stationary_start(game, stationary))

    assert bool(result.status.converged)
    assert int(result.status.num_iterations) == 0
    torch.testing.assert_close(
        result.value, stationary.value.unsqueeze(-2) + growth, rtol=0.0, atol=SOLVED
    )
    torch.testing.assert_close(
        result.density,
        stationary.density.unsqueeze(-2).expand_as(result.density),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        result.order_rate,
        stationary.order_rate.unsqueeze(-2).expand_as(result.order_rate),
        rtol=0.0,
        atol=SOLVED,
    )


def turnpike_errors(game: Instance) -> list[dict[str, float]]:
    """Solve the game on every horizon and compare its middle with the ergodic solution.

    The density is compared in the $L^1$ norm. The value increment, the value
    up to a constant and the order rate are compared in the $L^1$ norm
    weighted by the stationary density, since far above the target the stock
    drains at the demand rate only and the value there settles late. The
    slope of the expected cost $J(T)$ between consecutive horizons is
    compared with the ergodic constant.
    """
    stationary = ErgodicSolver(tol=1e-11).solve(game.ergodic_problem())
    spacing = game.grid.spacing
    reference = stationary.density[0]
    constant = float(stationary.ergodic_constant[0])

    def weighted(error: torch.Tensor) -> float:
        return float(midpoint(error.abs() * reference, spacing=spacing))

    def centred(value: torch.Tensor) -> torch.Tensor:
        return value - midpoint(value * reference, spacing=spacing)

    rows: list[dict[str, float]] = []
    previous: tuple[float, float] | None = None
    for horizon in HORIZONS:
        problem = replace(game, horizon=horizon, steps=int(horizon)).problem()
        result = FixedPointSolver(**LONG_HORIZON_SOLVER).solve(problem)
        assert bool(result.status.converged)
        value, density = result.value[0], result.density[0]
        middle = problem.time_grid.steps // 2
        step = problem.time_grid.step_size
        cost = float(midpoint(value[0] * density[0], spacing=spacing))
        rows.append(
            {
                "density": float(
                    midpoint((density[middle] - reference).abs(), spacing=spacing)
                ),
                "increment": weighted(
                    (value[middle] - value[middle + 1]) / step - constant
                ),
                "value": weighted(
                    centred(value[middle]) - centred(stationary.value[0])
                ),
                "order_rate": weighted(
                    result.order_rate[0, middle] - stationary.order_rate[0]
                ),
                "slope": float("nan")
                if previous is None
                else abs((cost - previous[1]) / (horizon - previous[0]) - constant),
            }
        )
        previous = (horizon, cost)
    return rows


# Measured at T = 4, 8 and 16: the density distance falls from 2.0e-2 to
# 3.5e-4 on the congestion game and from 8.9e-2 to 8.1e-5 on the mean-target
# game, by a factor of 5.6 or more per doubling, and the slope is within
# 3e-5 of lambda at T = 16. Cardaliaguet, Lasry, Lions and Porretta (2012)
# prove the limit for a local coupling, the first game.
@pytest.mark.slow
@pytest.mark.parametrize(
    "game",
    [
        replace(CONGESTION, name="weak_congestion", coupling=1.0),
        replace(MEAN_TARGET, name="monotone_mean_target", coupling=(2.0, -1.0)),
    ],
    ids=lambda item: item.name,
)
def test_the_middle_of_a_long_horizon_approaches_the_ergodic_solution(
    game: Instance,
) -> None:
    rows = turnpike_errors(game)

    for name in ("density", "increment", "value", "order_rate"):
        for before, after in itertools.pairwise(rows):
            assert after[name] < before[name] / 4
    longest = rows[-1]
    assert longest["density"] < 1e-3
    assert longest["increment"] < 1e-2
    assert longest["value"] < 1e-2
    assert longest["order_rate"] < 1e-2
    assert longest["slope"] < 1e-4


# Several nodes and the fill factor.

RESULT_FIELDS = ("value", "density", "order_rate", "ergodic_constant")


def nodes_problem(**changes: Any) -> ErgodicProblem:
    """Return three order-rate games as the nodes of one problem.

    The nodes differ in every coefficient, and the last one is rationed.
    """
    arguments: dict[str, Any] = {
        "hamiltonian": OrderRateHamiltonian(
            torch.tensor([1.0, 0.5, 2.0], dtype=torch.float64),
            torch.tensor([0.5, 0.2, 0.3], dtype=torch.float64),
            torch.tensor([4.0, 2.0, 3.0], dtype=torch.float64),
        ),
        "grid": CONGESTION.grid,
        "demand": torch.tensor([0.8, 0.3, 0.5], dtype=torch.float64),
        "volatility": torch.tensor([0.5, 0.7, 0.6], dtype=torch.float64),
        "coupling_cost": LocalCouplingCost(
            torch.tensor([2.0, 0.0, 1.0], dtype=torch.float64)
        ),
        "fill_factor": torch.tensor([1.0, 1.0, 0.6], dtype=torch.float64),
    }
    arguments.update(changes)
    return ErgodicProblem(**arguments)


def node_problem(problem: ErgodicProblem, node: int) -> ErgodicProblem:
    """Return node `node` of `problem` as a problem of its own."""
    tensors = problem._node_tensors(torch.tensor([node]))
    costs = (
        tensors[f"hamiltonian.{name}"]
        for name in ("ordering_cost", "holding_cost", "backlog_cost")
    )
    return ErgodicProblem(
        hamiltonian=OrderRateHamiltonian(*costs),
        grid=problem.grid,
        demand=tensors["demand"],
        volatility=tensors["volatility"],
        coupling_cost=LocalCouplingCost(tensors["coupling_cost.congestion_cost"]),
        fill_factor=tensors["fill_factor"],
    )


def test_nodes_solved_together_equal_their_separate_solves() -> None:
    problem = nodes_problem()
    solver = ErgodicSolver(tol=1e-11)

    together = solver.solve(problem)

    assert bool(together.status.converged)
    assert together.status.converged.shape == ()
    assert together.value.shape == (3, CONGESTION.size)
    assert together.ergodic_constant.shape == (3,)
    counts = []
    for node in range(3):
        alone = solver.solve(node_problem(problem, node))
        counts.append(int(alone.status.num_iterations))
        for name in RESULT_FIELDS:
            torch.testing.assert_close(
                getattr(together, name)[node : node + 1],
                getattr(alone, name),
                rtol=0.0,
                atol=rounding_tolerance(torch.float64),
                msg=f"{name} of node {node}",
            )
    # The nodes take different numbers of iterations, each with its own
    # step lengths and its own flag, and the scenario reports the largest.
    assert len(set(counts)) > 1
    assert int(together.status.num_iterations) == max(counts)


def test_each_node_is_solved_by_its_own_stage() -> None:
    # The nodes of `test_each_scenario_of_a_batch_is_solved_by_its_own_stage`:
    # Newton's method solves the monotone coupling and hands the two herding
    # ones to policy iteration.
    weights = torch.tensor([-1.0, 0.5, 1.0], dtype=torch.float64)
    solver = ErgodicSolver(max_iter=30, tol=1e-11)

    together = solver.solve(herding_problem(weights))

    assert bool(together.status.converged)
    assert int(together.status.num_iterations) > solver.max_iter
    for node, weight in enumerate(weights):
        alone = solver.solve(herding_problem(weight.reshape(1)))
        for name in RESULT_FIELDS:
            torch.testing.assert_close(
                getattr(together, name)[node : node + 1],
                getattr(alone, name),
                rtol=0.0,
                atol=rounding_tolerance(torch.float64),
                msg=f"{name} of node {node}",
            )


def test_a_scenario_with_an_unsolved_node_is_reported_unconverged() -> None:
    # The herding node is solved by no stage within this budget.
    weights = torch.tensor([-1.0, 1.0], dtype=torch.float64)
    solver = ErgodicSolver(max_iter=POLICY_ITERATIONS - 2, tol=1e-9)

    together = solver.solve(herding_problem(weights))
    solved, unsolved = (
        solver.solve(herding_problem(weight.reshape(1))) for weight in weights
    )

    assert bool(solved.status.converged)
    assert not bool(unsolved.status.converged)
    assert not bool(together.status.converged)
    assert int(together.status.num_iterations) == 2 * solver.max_iter
    torch.testing.assert_close(
        together.status.residual, unsolved.status.residual, rtol=1e-12, atol=0.0
    )


def test_nodes_batch_like_scenarios() -> None:
    # Two scenarios of three nodes equal the two solves of three nodes.
    scales = torch.tensor([[1.0], [0.5]], dtype=torch.float64)
    demand = torch.tensor([0.8, 0.3, 0.5], dtype=torch.float64)
    solver = ErgodicSolver(tol=1e-11)

    batched = solver.solve(nodes_problem(demand=scales * demand))

    assert batched.value.shape == (2, 3, CONGESTION.size)
    assert batched.status.converged.shape == (2,)
    for index, scale in enumerate(scales):
        alone = solver.solve(nodes_problem(demand=scale * demand))
        for name in RESULT_FIELDS:
            torch.testing.assert_close(
                getattr(batched, name)[index],
                getattr(alone, name),
                rtol=0.0,
                atol=rounding_tolerance(torch.float64),
                msg=name,
            )
        assert int(batched.status.num_iterations[index]) == int(
            alone.status.num_iterations
        )


def test_solution_with_a_fill_factor_solves_the_discrete_system() -> None:
    problem = nodes_problem(
        fill_factor=torch.tensor([1.0, 0.7, 0.3], dtype=torch.float64)
    )

    result = ErgodicSolver(tol=1e-11).solve(problem)

    assert bool(result.status.converged)
    hjb, fokker_planck = equations(problem, result)
    assert float(hjb.abs().max()) <= SOLVED
    assert float(fokker_planck.abs().max()) <= SOLVED
    assert_stationary_density(problem, result, torch.float64)


def test_a_fill_factor_acts_as_a_higher_ordering_cost() -> None:
    # The Hamiltonian reads the fill factor through phi^2 / c only, so the
    # fill factor phi with the ordering cost c is the game without rationing
    # at the ordering cost c / phi^2, whose firms order phi times as much.
    fill, ordering_cost = 0.6, 1.5
    costs = replace(CONGESTION, costs=(ordering_cost, *CONGESTION.costs[1:]))
    rationed = costs.ergodic_problem()
    rationed = ErgodicProblem(
        hamiltonian=rationed.hamiltonian,
        grid=rationed.grid,
        demand=rationed.demand,
        volatility=rationed.volatility,
        coupling_cost=rationed.coupling_cost,
        fill_factor=fill,
    )
    costly = replace(
        CONGESTION, costs=(ordering_cost / fill**2, *CONGESTION.costs[1:])
    ).ergodic_problem()
    solver = ErgodicSolver(tol=1e-12)

    found, expected = solver.solve(rationed), solver.solve(costly)

    assert bool(found.status.converged)
    assert bool(expected.status.converged)
    for name in ("value", "density", "ergodic_constant"):
        torch.testing.assert_close(
            getattr(found, name), getattr(expected, name), rtol=0.0, atol=1e-9, msg=name
        )
    torch.testing.assert_close(
        fill * found.order_rate, expected.order_rate, rtol=0.0, atol=1e-9
    )


def test_without_any_fill_the_inventory_drifts_down_at_the_demand() -> None:
    # No order is filled, so the drift is the demand alone. The stationary
    # density of that birth-death chain is geometric, with the ratio of the
    # rate up, nu / h^2, to the rate down, nu / h^2 + D / h.
    game = replace(CONGESTION, coupling=None)
    problem = game.ergodic_problem()
    problem = ErgodicProblem(
        hamiltonian=problem.hamiltonian,
        grid=problem.grid,
        demand=problem.demand,
        volatility=problem.volatility,
        fill_factor=0.0,
    )
    spacing = game.grid.spacing
    diffusion = 0.5 * game.volatility**2
    ratio = 1.0 / (1.0 + game.demand * spacing / diffusion)

    result = ErgodicSolver(tol=1e-11).solve(problem)

    assert bool(result.status.converged)
    assert float(result.order_rate.abs().max()) == 0.0
    torch.testing.assert_close(
        result.density[..., 1:],
        ratio * result.density[..., :-1],
        rtol=1e-10,
        atol=0.0,
    )
    hjb, fokker_planck = equations(problem, result)
    assert float(hjb.abs().max()) <= SOLVED
    assert float(fokker_planck.abs().max()) <= SOLVED


def stockout_errors(size: int) -> torch.Tensor:
    """Return the distance of the stockouts of four nodes from the critical ratio.

    The nodes of `NEWSVENDOR_NODES` share the holding cost 0.2 and the
    backlog cost 2 and differ in the demand, the fill factor, the volatility
    and the ordering cost.
    """
    problem = newsvendor_problem([(0.2, 2.0)], size=size)
    result = ErgodicSolver(tol=1e-11).solve(problem)
    assert bool(result.status.converged.all())
    stockout = lower_partial_moment(result.density, 0.0, grid=problem.grid)
    return (stockout - newsvendor_stockout_probability(0.2, 2.0)).abs()


def test_the_stockout_probability_approaches_the_newsvendor_ratio() -> None:
    # The identity of `newsvendor_stockout_probability` holds for every
    # demand, fill factor, volatility and ordering cost. The scheme leaves
    # an error that more than halves when the grid spacing does (measured:
    # 3.5e-3 and 1.2e-3 at most).
    coarse, fine = stockout_errors(73), stockout_errors(145)

    assert float(coarse.max()) < 5e-3
    assert float(fine.max()) < 2e-3
    assert bool((fine < 0.5 * coarse).all())


def test_a_problem_with_a_network_is_rejected() -> None:
    problem = nodes_problem(network=SupplyNetwork.serial(3))

    with pytest.raises(ValueError, match=r"GaussSeidelSolver\(ErgodicSolver\(\)\)"):
        ErgodicSolver().solve(problem)


def test_vmap_over_the_fill_factor_of_nodes_equals_the_batched_solve() -> None:
    fills = torch.tensor([[1.0, 0.9, 0.6], [0.5, 1.0, 0.8]], dtype=torch.float64)
    solver = ErgodicSolver(max_iter=30, tol=1e-11)

    def solve(fill: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        result = solver.solve(nodes_problem(fill_factor=fill))
        return result.density, result.ergodic_constant

    density, constant = torch.func.vmap(solve)(fills)
    batched = solver.solve(nodes_problem(fill_factor=fills))

    tolerance = rounding_tolerance(torch.float64)
    torch.testing.assert_close(density, batched.density, rtol=0.0, atol=tolerance)
    torch.testing.assert_close(
        constant, batched.ergodic_constant, rtol=0.0, atol=tolerance
    )


def test_nodes_preserve_device_and_dtype(
    device: torch.device, dtype: torch.dtype
) -> None:
    problem = nodes_problem().to(device=device, dtype=dtype)
    tol = 1e-10 if dtype == torch.float64 else 1e-3

    result = ErgodicSolver(tol=tol).solve(problem)

    assert bool(result.status.converged)
    for tensor in (result.value, result.density, result.order_rate):
        assert tensor.shape == (3, CONGESTION.size)
        assert tensor.device.type == device.type
        assert tensor.dtype == dtype
    assert result.ergodic_constant.shape == (3,)
    assert result.status.converged.shape == ()
    reference = ErgodicSolver(tol=1e-11).solve(nodes_problem())
    # Float32 is checked against float64 with an upper bound only.
    error = (result.ergodic_constant.double().cpu() - reference.ergodic_constant).abs()
    assert float(error.max()) <= (1e-9 if dtype == torch.float64 else 1e-3)


def test_host_syncs_do_not_grow_with_the_nodes(
    host_sync_counter: HostSyncCounter,
) -> None:
    problem = nodes_problem()
    solver = ErgodicSolver(tol=1e-11)

    with host_sync_counter() as together:
        solver.solve(problem)
    with host_sync_counter() as never:
        ErgodicSolver(**UNROLLED).solve(problem)
    alone = []
    for node in range(3):
        with host_sync_counter() as syncs:
            solver.solve(node_problem(problem, node))
        alone.append(len(syncs))

    # One read per checkpoint for all the nodes, so as many as the slowest
    # node needs in each stage, and fewer than the separate solves together.
    assert max(alone) <= len(together) < sum(alone)
    assert never == []


# Batches, options, devices and dtypes.


def test_batched_solve_equals_looped_solves() -> None:
    costs = torch.tensor([[0.5], [2.0], [8.0]], dtype=torch.float64)
    batched = ErgodicSolver(tol=1e-11).solve(congestion_problem(costs))

    for index, cost in enumerate(costs):
        alone = ErgodicSolver(tol=1e-11).solve(congestion_problem(cost))
        for name in ("value", "density", "order_rate", "ergodic_constant"):
            torch.testing.assert_close(
                getattr(batched, name)[index],
                getattr(alone, name),
                rtol=0.0,
                atol=rounding_tolerance(torch.float64),
            )
        assert int(batched.status.num_iterations[index]) == int(
            alone.status.num_iterations
        )


def test_vmap_of_a_solve_equals_the_batched_solve() -> None:
    costs = torch.tensor([[0.5], [2.0], [8.0]], dtype=torch.float64)
    solver = ErgodicSolver(max_iter=30, tol=1e-11)

    def solve(cost: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        result = solver.solve(congestion_problem(cost))
        return result.density, result.ergodic_constant

    density, constant = torch.func.vmap(solve)(costs)
    batched = solver.solve(congestion_problem(costs))

    tolerance = rounding_tolerance(torch.float64)
    torch.testing.assert_close(density, batched.density, rtol=0.0, atol=tolerance)
    torch.testing.assert_close(
        constant, batched.ergodic_constant, rtol=0.0, atol=tolerance
    )


def test_result_does_not_depend_on_check_interval() -> None:
    costs = torch.tensor([[0.5], [8.0]], dtype=torch.float64)
    problem = congestion_problem(costs)

    every = ErgodicSolver(tol=1e-11, check_interval=1).solve(problem)
    rarely = ErgodicSolver(tol=1e-11, check_interval=4).solve(problem)

    for name in ("value", "density", "order_rate", "ergodic_constant"):
        assert torch.equal(getattr(every, name), getattr(rarely, name))
    assert torch.equal(every.status.num_iterations, rarely.status.num_iterations)


def test_an_unconverged_solve_is_reported_and_returned() -> None:
    result = ErgodicSolver(max_iter=1, tol=1e-11).solve(congestion_problem(8.0))

    # One iteration of Newton's method and one of policy iteration.
    assert not bool(result.status.converged)
    assert int(result.status.num_iterations) == 2
    assert float(result.status.residual) > 1e-11
    assert bool(result.density.isfinite().all())


@pytest.mark.parametrize("hjb_start", ["zero", "running_cost"])
def test_solve_preserves_device_and_dtype(
    device: torch.device, dtype: torch.dtype, hjb_start: Literal["zero", "running_cost"]
) -> None:
    problem = congestion_problem(dtype=dtype, device=device.type)
    tol = 1e-10 if dtype == torch.float64 else 1e-3

    result = ErgodicSolver(tol=tol, hjb_start=hjb_start).solve(problem)

    assert bool(result.status.converged)
    for tensor in (result.value, result.density, result.order_rate):
        assert tensor.shape == (1, CONGESTION.size)
        assert tensor.device.type == device.type
        assert tensor.dtype == dtype
    assert result.ergodic_constant.shape == (1,)
    assert result.ergodic_constant.dtype == dtype
    assert result.status.residual.device.type == device.type
    reference = ErgodicSolver(tol=1e-11).solve(congestion_problem())
    # Float32 is checked against float64 with an upper bound only.
    error = (result.ergodic_constant.double().cpu() - reference.ergodic_constant).abs()
    assert float(error) <= (1e-9 if dtype == torch.float64 else 1e-3)


def test_policy_iteration_preserves_device_and_dtype(
    device: torch.device, dtype: torch.dtype
) -> None:
    problem = HERDING_WITHOUT_DEMAND.ergodic_problem(dtype=dtype, device=device.type)
    solver = ErgodicSolver(max_iter=30, tol=1e-10 if dtype == torch.float64 else 1e-3)

    result = solver.solve(problem)

    assert bool(result.status.converged)
    assert int(result.status.num_iterations) > solver.max_iter
    for tensor in (result.value, result.density, result.order_rate):
        assert tensor.shape == (1, HERDING_WITHOUT_DEMAND.size)
        assert tensor.device.type == device.type
        assert tensor.dtype == dtype
    assert result.ergodic_constant.dtype == dtype
    assert result.status.num_iterations.device.type == device.type
    reference = ErgodicSolver(tol=1e-11).solve(HERDING_WITHOUT_DEMAND.ergodic_problem())
    # Float32 is checked against float64 with an upper bound only.
    error = (result.ergodic_constant.double().cpu() - reference.ergodic_constant).abs()
    assert float(error) <= (1e-9 if dtype == torch.float64 else 1e-3)


def test_half_precision_is_solved_in_float32(half_dtype: torch.dtype) -> None:
    half = congestion_problem().to(half_dtype)
    reference = congestion_problem().to(half_dtype).float()

    result = ErgodicSolver(tol=1e-3).solve(half)
    expected = ErgodicSolver(tol=1e-3).solve(reference)

    # The cell averages of the running cost come back in the dtype of the
    # coefficients and are rounded once. Everything else runs in float32.
    assert result.density.dtype == result.ergodic_constant.dtype == half_dtype
    assert bool(result.status.converged)
    for name in ("value", "density", "ergodic_constant"):
        torch.testing.assert_close(
            getattr(result, name).float(),
            getattr(expected, name),
            rtol=2 * torch.finfo(half_dtype).eps,
            atol=2 * torch.finfo(half_dtype).eps,
        )


# Gradients.


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["linear_quadratic", "order_rate"])
def test_gradients_of_an_unrolled_solve_are_correct(kind: str) -> None:
    # The grid has no point at zero inventory, a kink of the order-rate
    # Hamiltonian, where a finite difference cannot match the derivative.
    grid = Grid(lower=-2.5, upper=2.5, size=6)
    first = {"linear_quadratic": [1.0, 1.0, 2.0], "order_rate": [1.0, 0.5, 2.0]}
    inputs = tuple(
        torch.tensor([value], dtype=torch.float64).requires_grad_()
        for value in (*first[kind], 0.5, 0.6, 0.8, 2.0, 0.5)
    )

    def solve(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
        *costs, demand, volatility, fill, deviation_cost, mean_weight = tensors
        hamiltonian = (
            LinearQuadraticHamiltonian(*costs)
            if kind == "linear_quadratic"
            else OrderRateHamiltonian(*costs)
        )
        problem = ErgodicProblem(
            hamiltonian=hamiltonian,
            grid=grid,
            demand=demand,
            volatility=volatility,
            coupling_cost=MeanTargetCouplingCost(deviation_cost, mean_weight),
            fill_factor=fill,
        )
        result = ErgodicSolver(**UNROLLED).solve(problem)
        return result.value, result.density, result.order_rate, result.ergodic_constant

    # Every tensor input of the problem: the costs of the Hamiltonian, the
    # demand, the volatility, the fill factor and the coupling.
    assert gradcheck(solve, inputs)
    assert gradgradcheck(solve, inputs)


def test_gradient_of_a_converged_solve_matches_finite_differences() -> None:
    cost = nn.Parameter(torch.tensor([2.0], dtype=torch.float64))
    result = ErgodicSolver(tol=1e-12).solve(congestion_problem(cost))
    result.ergodic_constant.sum().backward()

    step = 1e-5
    above, below = (
        ErgodicSolver(tol=1e-12)
        .solve(congestion_problem(2.0 + sign * step))
        .ergodic_constant
        for sign in (1.0, -1.0)
    )
    difference = (above - below) / (2 * step)

    assert cost.grad is not None
    torch.testing.assert_close(cost.grad, difference, rtol=1e-6, atol=0.0)


@pytest.mark.parametrize("max_iter", [20, 60])
def test_gradient_through_policy_iteration_matches_finite_differences(
    max_iter: int,
) -> None:
    # Newton's method uses the budget of 20 iterations, and with 60 it is
    # interrupted by the handover.
    cost = nn.Parameter(torch.tensor([1.0], dtype=torch.float64))
    solver = ErgodicSolver(max_iter=max_iter, tol=1e-12)
    result = solver.solve(herding_problem(deviation_cost=cost))
    result.ergodic_constant.sum().backward()

    step = 1e-5
    above, below = (
        solver.solve(herding_problem(deviation_cost=1.0 + sign * step)).ergodic_constant
        for sign in (1.0, -1.0)
    )
    difference = (above - below) / (2 * step)

    assert 20 < int(result.status.num_iterations) < 60
    assert cost.grad is not None
    torch.testing.assert_close(cost.grad, difference, rtol=1e-6, atol=0.0)


def test_gradient_through_a_resumed_solve_matches_finite_differences() -> None:
    cost = nn.Parameter(torch.tensor([RECOVERING_COST], dtype=torch.float64))
    solver = ErgodicSolver(max_iter=40, tol=1e-11)
    result = solver.solve(strong_congestion_problem(cost))
    result.ergodic_constant.sum().backward()

    step = 1e-4
    above, below = (
        solver.solve(
            strong_congestion_problem(RECOVERING_COST + sign * step)
        ).ergodic_constant
        for sign in (1.0, -1.0)
    )
    difference = (above - below) / (2 * step)

    assert int(result.status.num_iterations) > solver.max_iter
    assert cost.grad is not None
    torch.testing.assert_close(cost.grad, difference, rtol=1e-6, atol=0.0)


# Starts from a guess of the density.

# Target of the Hamiltonian in the game with a saturating mean target, at
# which it has three equilibria, with means near -1.46, -0.07 and 1.68.
SATURATING_TARGET = 0.5


def saturating_equilibria() -> list[ErgodicLinearQuadraticEquilibrium]:
    """Return the three equilibria of the saturating game in closed form."""
    return saturating_target_equilibria(
        target=SATURATING_TARGET, **SATURATING_TARGET_GAME
    )


def guess_around(mean: float, size: int, deviation: float = 0.5) -> torch.Tensor:
    """Return a normal density of mass one on the grid of the saturating game."""
    grid = saturating_target_problem(0.0, size=size).grid
    points = grid.points(dtype=torch.float64)
    return gaussian_density(
        points, grid.spacing, mean=mean, deviation=deviation
    ).unsqueeze(0)


def saturating_errors(size: int) -> list[dict[str, float]]:
    """Solve the saturating game from a guess at each equilibrium, return the errors."""
    equilibria = saturating_equilibria()
    guess = torch.stack([guess_around(item.mean, size) for item in equilibria])
    problem = saturating_target_problem(
        SATURATING_TARGET, size=size, density_guess=guess
    )

    result = ErgodicSolver(tol=1e-11).solve(problem)

    assert bool(result.status.converged.all())
    points = problem.grid.points(dtype=torch.float64)
    return [
        item.errors(
            result.value[index, 0],
            result.density[index, 0],
            result.order_rate[index, 0],
            result.ergodic_constant[index, 0],
            points=points,
            spacing=problem.grid.spacing,
        )
        for index, item in enumerate(equilibria)
    ]


def test_a_guess_selects_the_equilibrium_next_to_it_at_first_order() -> None:
    coarse, fine = saturating_errors(161), saturating_errors(321)

    # One batch holds a guess at each of the three equilibria, the middle
    # one included, and every scenario converges to its own.
    assert len(fine) == 3
    for before, after in zip(coarse, fine, strict=True):
        assert after["mean"] < 1e-5
        assert after["density"] < 0.02
        for name in ("value", "order_rate", "ergodic_constant", "variance", "density"):
            assert 1.7 < before[name] / after[name] < 2.3


def test_without_a_guess_the_saturating_game_is_solved_at_one_equilibrium() -> None:
    lower, middle, upper = saturating_equilibria()
    problem = saturating_target_problem(SATURATING_TARGET, size=161)
    points = problem.grid.points(dtype=torch.float64)

    result = ErgodicSolver(tol=1e-11).solve(problem)

    # From the uniform density the solver reaches the middle equilibrium.
    mean = float(midpoint(points * result.density, spacing=problem.grid.spacing))
    assert bool(result.status.converged)
    assert mean == pytest.approx(middle.mean, abs=1e-4)
    assert abs(mean - lower.mean) > 1.0
    assert abs(mean - upper.mean) > 1.0


@pytest.mark.parametrize("deviation", [0.3, 1.0])
def test_the_equilibrium_reached_does_not_depend_on_the_shape_of_the_guess(
    deviation: float,
) -> None:
    upper = saturating_equilibria()[2]
    problem = saturating_target_problem(SATURATING_TARGET, size=161)
    points = problem.grid.points(dtype=torch.float64)

    # A guess with the mean of the upper equilibrium shifted by 0.3 and
    # another spread. The coupling reads the guess through its mean.
    guess = guess_around(upper.mean + 0.3, 161, deviation)
    result = ErgodicSolver(tol=1e-11).solve(with_density_guess(problem, guess))

    mean = float(midpoint(points * result.density, spacing=problem.grid.spacing))
    assert bool(result.status.converged)
    assert mean == pytest.approx(upper.mean, abs=1e-4)


def test_a_solve_from_its_own_density_starts_at_the_equilibrium() -> None:
    problem = congestion_problem()
    cold = ErgodicSolver(tol=1e-11).solve(problem)

    warm = ErgodicSolver(tol=1e-11).solve(with_density_guess(problem, cold.density))

    # The HJB equation at the density of the equilibrium has its value as
    # solution, so the coupled equations hold at the start, up to the
    # tolerance of the HJB stage: at most one coupled iteration is left.
    assert int(cold.status.num_iterations) > 2
    assert int(warm.status.num_iterations) <= 1
    assert bool(warm.status.converged)
    for name in ("value", "density", "order_rate", "ergodic_constant"):
        torch.testing.assert_close(
            getattr(warm, name), getattr(cold, name), rtol=0.0, atol=1e-9
        )


@pytest.mark.parametrize("size", [401, 1601])
def test_running_cost_start_solves_fine_grid_transport(
    size: int, device: torch.device
) -> None:
    problem = replace(TRANSPORT_DOMINATED, size=size).ergodic_problem(
        device=str(device)
    )
    solver = ErgodicSolver(hjb_start="running_cost")
    result = solver.solve(problem)

    assert bool(result.status.converged)
    assert int(result.status.num_iterations) == 0
    hjb, fp = equations(problem, result)
    assert float(hjb.abs().max()) <= solver.tol
    assert float(fp.abs().max()) <= solver.tol
    assert_stationary_density(problem, result, torch.float64)


def test_running_cost_start_centres_each_node_and_broadcasts_over_scenarios() -> None:
    demand = torch.tensor([[0.5], [0.8]], dtype=torch.float64).expand(2, 3)
    problem = nodes_problem(demand=demand)
    system = ergodic._System.of(problem)
    start = system.initial_value("running_cost")
    cost = problem.hamiltonian.running_cost(problem.grid)
    expected = cost - cost.mean(dim=-1, keepdim=True)
    torch.testing.assert_close(start[..., :-1], expected.expand(2, 3, -1))
    assert bool((start[..., -1] == 0).all())


def test_a_game_without_coupling_does_not_read_the_guess(
    host_sync_counter: HostSyncCounter,
) -> None:
    problem = uncoupled_problem()
    with host_sync_counter() as cold_syncs:
        cold = ErgodicSolver(tol=1e-11).solve(problem)
    guess = torch.full_like(cold.density, math.nan)

    with host_sync_counter() as warm_syncs:
        warm = ErgodicSolver(tol=1e-11).solve(with_density_guess(problem, guess))

    for name in ("value", "density", "order_rate", "ergodic_constant"):
        assert torch.equal(getattr(warm, name), getattr(cold, name)), name
    assert warm_syncs == cold_syncs


def test_batched_guesses_equal_looped_solves() -> None:
    costs = torch.tensor([[0.5], [2.0], [4.0]], dtype=torch.float64)
    problem = congestion_problem(costs)
    # The guess of each scenario is the equilibrium of another one.
    guess = ErgodicSolver(tol=1e-11).solve(problem).density.flip(0)

    batched = ErgodicSolver(tol=1e-11).solve(with_density_guess(problem, guess))

    for scenario, cost in enumerate(costs[:, 0].tolist()):
        single = ErgodicSolver(tol=1e-11).solve(
            with_density_guess(congestion_problem(cost), guess[scenario])
        )
        for name in ("value", "density", "order_rate", "ergodic_constant"):
            torch.testing.assert_close(
                getattr(batched, name)[scenario],
                getattr(single, name),
                rtol=0.0,
                atol=1e-10,
            )
    assert bool(batched.status.converged.all())


def test_a_guess_shared_by_every_node_and_scenario_broadcasts() -> None:
    costs = torch.tensor([[0.5], [2.0]], dtype=torch.float64)
    problem = congestion_problem(costs)
    guess = ErgodicSolver(tol=1e-11).solve(congestion_problem(1.0)).density

    shared = ErgodicSolver(**UNROLLED).solve(with_density_guess(problem, guess[0]))
    repeated = ErgodicSolver(**UNROLLED).solve(
        with_density_guess(problem, guess.expand(2, 1, -1).clone())
    )

    for name in ("value", "density", "order_rate", "ergodic_constant"):
        assert torch.equal(getattr(shared, name), getattr(repeated, name)), name


def test_vmap_over_the_guess_equals_the_batched_solve() -> None:
    costs = torch.tensor([[0.5], [2.0], [4.0]], dtype=torch.float64)
    guess = ErgodicSolver(tol=1e-11).solve(congestion_problem(costs)).density.flip(0)

    def solve(cost: torch.Tensor, density: torch.Tensor) -> torch.Tensor:
        problem = with_density_guess(congestion_problem(cost), density)
        result: torch.Tensor = ErgodicSolver(**UNROLLED).solve(problem).density
        return result

    mapped = torch.func.vmap(solve)(costs, guess)
    expected = (
        ErgodicSolver(**UNROLLED)
        .solve(with_density_guess(congestion_problem(costs), guess))
        .density
    )

    torch.testing.assert_close(
        mapped, expected, rtol=0.0, atol=rounding_tolerance(torch.float64)
    )


def test_a_solve_from_a_guess_preserves_device_and_dtype(
    device: torch.device, dtype: torch.dtype
) -> None:
    problem = congestion_problem(dtype=dtype, device=device.type)
    tol = 1e-10 if dtype == torch.float64 else 1e-2
    cold = ErgodicSolver(tol=tol).solve(problem)

    warm = ErgodicSolver(tol=tol).solve(with_density_guess(problem, cold.density))

    assert bool(warm.status.converged)
    for tensor in (warm.value, warm.density, warm.order_rate, warm.ergodic_constant):
        assert tensor.device.type == device.type
        assert tensor.dtype == dtype


def test_gradients_with_respect_to_the_guess_are_correct() -> None:
    grid = Grid(lower=-2.5, upper=2.5, size=6)
    points = grid.points(dtype=torch.float64)
    density = torch.exp(-0.5 * (points - 0.4) ** 2)
    density = (density / midpoint(density, spacing=grid.spacing)).unsqueeze(0)
    inputs = (
        density.clone().requires_grad_(),
        torch.tensor([0.5], dtype=torch.float64, requires_grad=True),
    )

    def solve(guess: torch.Tensor, demand: torch.Tensor) -> tuple[torch.Tensor, ...]:
        problem = ErgodicProblem(
            hamiltonian=LinearQuadraticHamiltonian(1.0, 1.0, 2.0, dtype=torch.float64),
            grid=grid,
            demand=demand,
            volatility=0.6,
            coupling_cost=MeanTargetCouplingCost(2.0, 0.5, dtype=torch.float64),
            density_guess=guess,
        )
        # One iteration of each stage, so that the result still depends on
        # the start.
        result = ErgodicSolver(max_iter=1, tol=1e-300, check_interval=5).solve(problem)
        return result.value, result.density, result.order_rate, result.ergodic_constant

    assert gradcheck(solve, inputs)
    assert gradgradcheck(solve, inputs)
    # The value is normalised to sum to zero, so the dependence on the
    # guess is read from the ergodic constant.
    *_, constant = solve(*inputs)
    (gradient,) = torch.autograd.grad(constant.sum(), inputs[0])
    assert float(gradient.abs().amax()) > 1e-3


# Budgets.


def test_host_syncs_are_one_per_checkpoint(host_sync_counter: HostSyncCounter) -> None:
    problem = uncoupled_problem()

    with host_sync_counter() as every:
        result = ErgodicSolver(tol=1e-11, check_interval=1).solve(problem)
    with host_sync_counter() as rarely:
        ErgodicSolver(tol=1e-11, check_interval=4).solve(problem)
    with host_sync_counter() as never:
        ErgodicSolver(**UNROLLED).solve(problem)

    # The HJB stage converges at its last iteration and the coupled stage at
    # its start, after which one iteration reaches the first checkpoint.
    assert int(result.status.num_iterations) == 0
    assert every == ["__bool__"] * (HJB_ITERATIONS + 1)
    assert rarely == ["__bool__"] * (HJB_ITERATIONS // 4 + 1)
    assert never == []


def test_host_syncs_with_policy_iteration_are_one_per_checkpoint(
    host_sync_counter: HostSyncCounter,
) -> None:
    problem = HERDING_WITHOUT_DEMAND.ergodic_problem()
    solver = ErgodicSolver(max_iter=20, tol=1e-9)

    with host_sync_counter() as every:
        result = solver.solve(problem)
    with host_sync_counter() as never:
        ErgodicSolver(max_iter=20, tol=1e-9, check_interval=21).solve(problem)

    # Newton's method uses its budget, and policy iteration stops at the
    # checkpoint where it has converged.
    assert bool(result.status.converged)
    reads = HERDING_HJB_ITERATIONS + solver.max_iter + POLICY_ITERATIONS
    assert every == ["__bool__"] * reads
    assert never == []


def test_the_handover_adds_one_host_read(host_sync_counter: HostSyncCounter) -> None:
    problem = strong_congestion_problem(RECOVERING_COST)
    solver = ErgodicSolver(max_iter=40, tol=1e-10)
    with host_sync_counter() as syncs:
        result = solver.solve(problem)
    with host_sync_counter() as solved_by_newton:
        weak = solver.solve(strong_congestion_problem(8.0))

    # One read per checkpoint of the HJB stage, of Newton's method, which is
    # interrupted at the handover and resumed, and of policy iteration, which
    # uses its budget. The read at the end of Newton's method tells whether
    # policy iteration is needed, and it is not made before the fifth
    # iteration, when no game can have been handed over.
    assert bool(result.status.converged)
    reads = STRONG_HJB_ITERATIONS + RECOVERING_ITERATIONS + solver.max_iter
    assert syncs == ["__bool__"] * (reads + 1)
    count = int(weak.status.num_iterations)
    assert 5 <= count < solver.max_iter
    assert solved_by_newton == ["__bool__"] * (STRONG_HJB_ITERATIONS + count + 1)


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype")
def test_solve_has_no_synchronising_operator_on_a_gpu() -> None:
    problem = congestion_problem(device="cuda")
    solver = ErgodicSolver(**UNROLLED)
    solver.solve(problem)
    torch.cuda.synchronize()

    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        solver.solve(problem)
    finally:
        torch.cuda.set_sync_debug_mode(previous)


@pytest.mark.gpu
@pytest.mark.parametrize(("size", "scenarios"), [(81, 16), (201, 16)])
def test_peak_memory_of_a_solve_stays_within_sixteen_jacobians(
    size: int, scenarios: int
) -> None:
    # Measured 15.1 and 15.2 Jacobians of (Nx + 1)^2 entries per scenario,
    # most of them the Jacobian-vector products of the equations.
    options: dict[str, Any] = {"dtype": torch.float64, "device": "cuda"}
    costs = torch.linspace(0.5, 4.0, scenarios, **options)
    problem = ErgodicProblem(
        hamiltonian=OrderRateHamiltonian(*CONGESTION.costs, **options),
        grid=replace(CONGESTION, size=size).grid,
        demand=CONGESTION.demand,
        volatility=CONGESTION.volatility,
        coupling_cost=LocalCouplingCost(costs[:, None]),
    )
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    ErgodicSolver(max_iter=1, tol=1e-300, check_interval=2).solve(problem)
    torch.cuda.synchronize()

    jacobian = 8 * scenarios * (size + 1) ** 2
    assert torch.cuda.max_memory_allocated() - before <= 16 * jacobian


def test_operation_count_per_iteration_is_fixed(
    operation_counter: OperationCounter,
) -> None:
    problem = uncoupled_problem()
    counts = []
    for max_iter in (1, 2):
        with operation_counter() as operations:
            ErgodicSolver(max_iter=max_iter, tol=1e-300, check_interval=5).solve(
                problem
            )
        counts.append(len(operations))

    # One more iteration of the HJB stage, of the coupled stage and of the
    # policy iteration. The coupled stage builds a Jacobian and solves a
    # dense system, the other two solve a bordered tridiagonal system, and
    # the first two search along the direction. Shapes fix the count.
    assert counts[1] - counts[0] == OPERATIONS_PER_ITERATION


# Graph capture inside the solver (`cuda_graph=True`).


def assert_equal_results(found: ErgodicResult, expected: ErgodicResult) -> None:
    """Assert that two results agree bit for bit, the status included."""
    for name in RESULT_FIELDS:
        assert torch.equal(getattr(found, name), getattr(expected, name))
    for name in ("converged", "num_iterations", "residual"):
        assert torch.equal(getattr(found.status, name), getattr(expected.status, name))


def scenarios_problem(device: str = "cpu") -> ErgodicProblem:
    """Return the game with three congestion costs, solved in different iterations."""
    costs = torch.tensor([[0.5], [2.0], [8.0]], dtype=torch.float64, device=device)
    return congestion_problem(costs, device=device)


def test_cuda_graph_off_a_gpu_is_the_eager_solve(
    operation_counter: OperationCounter,
) -> None:
    problem = scenarios_problem()
    options: dict[str, Any] = {"tol": 1e-10, "check_interval": 2}

    with operation_counter() as eager_operations:
        expected = ErgodicSolver(**options).solve(problem)
    with operation_counter() as graph_operations:
        found = ErgodicSolver(**options, cuda_graph=True).solve(problem)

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
    # (4, 10) ends every stage with an eager block of two iterations, and
    # (2, 3) has one full block only, so it never captures.
    problem = scenarios_problem("cuda")
    options: dict[str, Any] = {
        "tol": 1e-10,
        "check_interval": check_interval,
        "max_iter": max_iter,
    }

    with as_if_captured():
        expected = ErgodicSolver(**options).solve(problem)
        found = ErgodicSolver(**options, cuda_graph=True).solve(problem)

    assert_equal_results(found, expected)


@pytest.mark.gpu
def test_a_graph_solve_with_policy_iteration_equals_the_eager_solve() -> None:
    problem = HERDING_WITHOUT_DEMAND.ergodic_problem(device="cuda")
    options: dict[str, Any] = {"max_iter": 20, "tol": 1e-9}

    with as_if_captured():
        expected = ErgodicSolver(**options).solve(problem)
        found = ErgodicSolver(**options, cuda_graph=True).solve(problem)

    assert bool(found.status.converged)
    assert int(found.status.num_iterations) == 20 + POLICY_ITERATIONS
    assert_equal_results(found, expected)


@pytest.mark.gpu
def test_a_resumed_graph_solve_equals_the_eager_solve_bit_for_bit() -> None:
    costs = torch.tensor([[2.0], [RECOVERING_COST]], dtype=torch.float64)
    problem = strong_congestion_problem(costs.cuda(), device="cuda")
    options: dict[str, Any] = {"max_iter": 60, "tol": 1e-10, "check_interval": 2}

    with as_if_captured():
        expected = ErgodicSolver(**options).solve(problem)
        found = ErgodicSolver(**options, cuda_graph=True).solve(problem)

    assert bool(found.status.converged.all())
    assert int(found.status.num_iterations.max()) > 60
    assert_equal_results(found, expected)


@pytest.mark.gpu
@pytest.mark.parametrize("hjb_start", ["zero", "running_cost"])
def test_a_graph_solve_from_a_guess_equals_the_eager_solve_bit_for_bit(
    hjb_start: Literal["zero", "running_cost"],
) -> None:
    problem = scenarios_problem("cuda")
    # The guess of each scenario is the equilibrium of another one, so the
    # solves need several blocks, and the second one is captured.
    guess = ErgodicSolver(tol=1e-10).solve(problem).density.flip(0)
    guessed = with_density_guess(problem, guess)
    options: dict[str, Any] = {
        "tol": 1e-10,
        "check_interval": 1,
        "hjb_start": hjb_start,
    }

    with as_if_captured():
        expected = ErgodicSolver(**options).solve(guessed)
        found = ErgodicSolver(**options, cuda_graph=True).solve(guessed)

    assert int(expected.status.num_iterations.max()) > 2
    assert_equal_results(found, expected)


@pytest.mark.gpu
def test_a_graph_solve_differs_from_the_eager_solve_by_rounding_only() -> None:
    problem = scenarios_problem("cuda")

    expected = ErgodicSolver(tol=1e-10).solve(problem)
    found = ErgodicSolver(tol=1e-10, cuda_graph=True).solve(problem)

    assert bool(found.status.converged.all())
    assert torch.equal(found.status.num_iterations, expected.status.num_iterations)
    for name in RESULT_FIELDS:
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
    # remainder. A stage of one block never captures.
    [(7, 2), (6, 2), (4, 1), (2, 0)],
)
def test_each_stage_captures_one_graph_and_replays_it_for_every_later_full_block(
    monkeypatch: pytest.MonkeyPatch,
    host_sync_counter: HostSyncCounter,
    max_iter: int,
    replays: int,
) -> None:
    problem = scenarios_problem("cuda")
    solver = ErgodicSolver(
        tol=1e-300, max_iter=max_iter, check_interval=2, cuda_graph=True
    )
    spy = GraphSpy(monkeypatch)

    with host_sync_counter() as syncs:
        solver.solve(problem)

    # The HJB stage, Newton's method and policy iteration each use their
    # budget, since the tolerance is never reached.
    assert (spy.captures, spy.replays) == (3 * int(replays > 0), 3 * replays)
    # One host read per checkpoint, as in an eager solve, and the one device
    # synchronisation of `torch.cuda.graph` per capture.
    assert syncs == ["__bool__"] * (3 * (max_iter // 2))
    assert spy.synchronizations == spy.captures


@pytest.mark.gpu
def test_a_solve_recorded_by_autograd_runs_eagerly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def problem() -> ErgodicProblem:
        cost = nn.Parameter(torch.tensor(2.0, dtype=torch.float64, device="cuda"))
        return congestion_problem(cost, device="cuda")

    options: dict[str, Any] = {"tol": 1e-300, "max_iter": 4, "check_interval": 1}
    recorded, expected = problem(), problem()
    spy = GraphSpy(monkeypatch)

    ErgodicSolver(**options, cuda_graph=True).solve(
        recorded
    ).density.square().sum().backward()
    ErgodicSolver(**options).solve(expected).density.square().sum().backward()
    assert spy.captures == 0
    found = next(recorded.parameters()).grad
    reference = next(expected.parameters()).grad
    assert found is not None
    assert reference is not None
    assert torch.equal(found, reference)

    with torch.no_grad():
        ErgodicSolver(**options, cuda_graph=True).solve(recorded)
    assert spy.captures == 3


@pytest.mark.gpu
def test_vmap_of_a_graph_solve_runs_eagerly(monkeypatch: pytest.MonkeyPatch) -> None:
    costs = torch.tensor([0.5, 2.0], dtype=torch.float64, device="cuda")
    solver = ErgodicSolver(tol=1e-300, max_iter=4, check_interval=1, cuda_graph=True)
    spy = GraphSpy(monkeypatch)

    def density(cost: torch.Tensor) -> torch.Tensor:
        return solver.solve(congestion_problem(cost, device="cuda")).density

    found = torch.func.vmap(density)(costs)

    assert spy.captures == 0
    expected = ErgodicSolver(tol=1e-300, max_iter=4).solve(
        congestion_problem(costs[:, None], device="cuda")
    )
    torch.testing.assert_close(
        found, expected.density, rtol=0.0, atol=rounding_tolerance(torch.float64)
    )


@pytest.mark.gpu
def test_a_graph_solve_allocates_no_more_than_the_eager_solve() -> None:
    # The first jvp loads PyTorch's decompositions. Its import frames can
    # keep the first solve's tensors alive until cyclic garbage collection.
    # Initialise forward AD on the CPU before measuring either CUDA path.
    x = torch.zeros(1)
    torch.func.jvp(torch.neg, (x,), (x,))
    problem = scenarios_problem("cuda")
    options: dict[str, Any] = {"tol": 1e-300, "max_iter": 3, "check_interval": 1}
    peaks = []
    for cuda_graph in (False, True):
        solver = ErgodicSolver(**options, cuda_graph=cuda_graph)
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        result = solver.solve(problem)
        torch.cuda.synchronize()
        peaks.append(torch.cuda.max_memory_allocated() - baseline)
        del result
        assert torch.cuda.memory_allocated() == baseline

    assert peaks[1] <= peaks[0]


# Options.


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"cuda_graph": 1}, TypeError, "cuda_graph"),
        ({"hjb_start": None}, TypeError, "hjb_start"),
        ({"hjb_start": "uniform"}, ValueError, "hjb_start"),
        ({"max_iter": 0}, ValueError, "max_iter"),
        ({"max_iter": 2.0}, TypeError, "max_iter"),
        ({"tol": 0.0}, ValueError, "tol"),
        ({"tol": float("nan")}, ValueError, "tol"),
        ({"tol": "small"}, TypeError, "tol"),
        ({"check_interval": 0}, ValueError, "check_interval"),
        ({"validate": 1}, TypeError, "validate"),
    ],
)
def test_options_are_validated(
    options: dict[str, Any], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        ErgodicSolver(**options)


def test_a_problem_of_another_type_is_rejected() -> None:
    with pytest.raises(TypeError, match="ErgodicProblem"):
        ErgodicSolver().solve(CONGESTION.problem())  # type: ignore[arg-type]


def test_repr_shows_the_options() -> None:
    assert repr(ErgodicSolver(max_iter=7)) == (
        "ErgodicSolver(max_iter=7, tol=1e-08, check_interval=1, cuda_graph=False, "
        "validate=False)"
    )
    assert repr(ErgodicSolver(validate=True)).endswith("validate=True)")
    assert "cuda_graph=True" in repr(ErgodicSolver(cuda_graph=True))
    assert "hjb_start='running_cost'" in repr(ErgodicSolver(hjb_start="running_cost"))


# Truncation by the grid (D228, D230).

TRUNCATING_GRID = Grid(lower=-4.0, upper=8.0, size=49)


def truncated_problem(demand: torch.Tensor | float = 2.0) -> ErgodicProblem:
    """Return nodes whose ordering at the demand costs more than any backlog.

    Ordering at the demand 2 costs $c D^2 / 2 = 2$ per unit of time, and the
    backlog at the lower end of `TRUNCATING_GRID` costs $b |x_0| = 2$, so
    the density settles at that end. A demand of 0.5 stays inside the grid.
    """
    return ErgodicProblem(
        hamiltonian=OrderRateHamiltonian(1.0, 0.5, 0.5, dtype=torch.float64),
        grid=TRUNCATING_GRID,
        demand=demand,
        volatility=0.5,
    )


def test_validate_warns_when_the_grid_truncates_the_density() -> None:
    solver = ErgodicSolver(tol=1e-10, validate=True)

    with pytest.warns(
        UserWarning, match=r"100% .* lower end of the grid \[-4.0, 8.0\]"
    ):
        result = solver.solve(truncated_problem())

    # The mass piles up at the lower end, so the stockout probability is 1.
    assert bool(result.status.converged)
    ratios = result.relative_boundary_density()
    assert float(ratios[..., 0]) == 1.0
    assert float(ratios[..., 1]) < 1e-20
    stockout = lower_partial_moment(result.density, 0.0, grid=TRUNCATING_GRID)
    assert float(stockout) == pytest.approx(1.0, abs=1e-6)


def test_without_validate_a_truncated_density_raises_no_warning() -> None:
    # Warnings are errors in the test suite.
    result = ErgodicSolver(tol=1e-10).solve(truncated_problem())

    assert float(result.relative_boundary_density()[..., 0]) == 1.0


def test_validate_is_silent_when_every_density_decays_inside_the_grid() -> None:
    result = ErgodicSolver(tol=1e-10, validate=True).solve(nodes_problem())

    assert bool(result.status.converged)
    assert float(result.relative_boundary_density().max()) < 1e-3


def test_validate_warns_once_per_end_for_one_truncated_node_among_several() -> None:
    problem = truncated_problem(torch.tensor([0.5, 2.0, 0.5], dtype=torch.float64))

    with pytest.warns(UserWarning, match="lower end") as caught:
        result = ErgodicSolver(tol=1e-10, validate=True).solve(problem)

    assert len(caught) == 1
    ratios = result.relative_boundary_density()
    assert ratios.shape == (3, 2)
    assert ratios[1, 0].item() == 1.0
    assert float(ratios[[0, 2]].max()) < 1e-3


def test_validate_reads_one_value_on_the_host(
    host_sync_counter: HostSyncCounter,
) -> None:
    problem = nodes_problem()

    with host_sync_counter() as plain:
        ErgodicSolver(tol=1e-10).solve(problem)
    with host_sync_counter() as validated:
        ErgodicSolver(tol=1e-10, validate=True).solve(problem)

    assert validated == [*plain, "tolist"]


def test_validate_is_skipped_inside_vmap() -> None:
    solver = ErgodicSolver(tol=1e-10, validate=True)

    def ratios(demand: torch.Tensor) -> torch.Tensor:
        return solver.solve(truncated_problem(demand)).relative_boundary_density()

    # No value can be read under the map, so no warning, and no error.
    mapped = torch.func.vmap(ratios)(torch.tensor([2.0, 2.5], dtype=torch.float64))

    assert mapped.shape == (2, 1, 2)
    assert mapped[:, 0, 0].tolist() == [1.0, 1.0]
