"""Tests for `meanflux.solvers.continuation`.

The continuation is checked against a loop over the points, each solved
from the density of the point before, for every solver it wraps. Its use,
the detection of several equilibria by two passes in opposite directions,
is checked against the roots and the folds of the game with a saturating
mean target, which `tests/oracles.py` has in closed form.
"""

import functools
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import pytest
import torch
from torch.autograd import gradcheck, gradgradcheck

from meanflux import (
    ContinuationSolver,
    ErgodicProblem,
    ErgodicResult,
    ErgodicSolver,
    FiniteHorizonProblem,
    FiniteHorizonResult,
    FixedPointSolver,
    GaussSeidelSolver,
    Grid,
    LinearQuadraticHamiltonian,
    LocalCouplingCost,
    MeanTargetCouplingCost,
    NewtonSolver,
    OrderRateHamiltonian,
    SupplyNetwork,
    TimeGrid,
)
from meanflux.core import Solver
from meanflux.numerics import midpoint
from tests.fixture_types import HostSyncCounter, OperationCounter
from tests.instances import (
    CONGESTION,
    MEAN_TARGET,
    SATURATING_TARGET_GAME,
    batched_problem,
    saturating_target_problem,
    with_density_guess,
)
from tests.oracles import (
    gaussian_density,
    saturating_target_equilibria,
    saturating_target_folds,
)
from tests.tolerances import rounding_tolerance
from tools.operations import MemoryRecorder

FIELDS = ("value", "density", "order_rate")
ERGODIC_FIELDS = (*FIELDS, "ergodic_constant")
STATUS_FIELDS = ("converged", "num_iterations", "residual")

# A solve with a fixed number of iterations: the flags are never read.
UNROLLED: dict[str, Any] = {"max_iter": 2, "tol": 1e-300, "check_interval": 5}
ONE_ITERATION: dict[str, Any] = {"max_iter": 1, "tol": 1e-300, "check_interval": 5}

# Congestion costs of the points of the stationary congestion game.
CONGESTION_COSTS = (0.5, 2.0, 4.0, 8.0)

# Weights of the mean in the coupling of the points of the mean-target
# game, from a monotone coupling to herding.
MEAN_WEIGHTS = (-0.5, 0.5, 1.0)

# Tensor operations that the continuation adds to the solve of a point of
# an ergodic problem: one write of each of the four fields to the outputs
# (see `test_operation_count_per_point_is_fixed`).
OPERATIONS_PER_POINT = 4


def congestion_problem(
    congestion_cost: torch.Tensor | float,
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


def congestion_sequence(
    costs: Sequence[float] = CONGESTION_COSTS,
    *,
    dtype: torch.dtype = torch.float64,
    device: str = "cpu",
) -> ErgodicProblem:
    """Return the congestion game with one point per cost, batch shape `(K,)`."""
    column = torch.tensor(costs, dtype=dtype, device=device).unsqueeze(-1)
    return congestion_problem(column, dtype=dtype, device=device)


def mean_target_instances(size: int = 21, steps: int = 4) -> list[Any]:
    """Return the mean-target game at each weight of `MEAN_WEIGHTS`."""
    return [
        replace(MEAN_TARGET, coupling=(2.0, weight), size=size, steps=steps)
        for weight in MEAN_WEIGHTS
    ]


def looped(
    solver: Solver[Any, Any], problems: Sequence[Any], *, reverse: bool = False
) -> list[Any]:
    """Solve the problems in order, each from the density of the one before.

    The reference of the continuation, written as the loop that it replaces.
    The results come back in the order of `problems`.
    """
    order = range(len(problems) - 1, -1, -1) if reverse else range(len(problems))
    results: dict[int, Any] = {}
    guess: torch.Tensor | None = None
    for index in order:
        problem = problems[index]
        if guess is not None:
            problem = with_density_guess(problem, guess)
        results[index] = solver.solve(problem)
        guess = results[index].density
    return [results[index] for index in range(len(problems))]


def assert_points_equal(
    result: Any, references: Sequence[Any], fields: Sequence[str]
) -> None:
    """Assert that point `k` of `result` is `references[k]` bit for bit."""
    for index, reference in enumerate(references):
        for name in fields:
            assert torch.equal(getattr(result, name)[index], getattr(reference, name))
        for name in STATUS_FIELDS:
            assert torch.equal(
                getattr(result.status, name)[index], getattr(reference.status, name)
            )


# The points against a loop over them.


@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reverse"])
def test_each_point_is_solved_from_the_density_of_the_point_before(
    reverse: bool,
) -> None:
    solver = ErgodicSolver(tol=1e-11)
    problem = congestion_sequence()

    result = ContinuationSolver(solver, reverse=reverse).solve(problem)

    references = looped(
        solver, [congestion_problem(cost) for cost in CONGESTION_COSTS], reverse=reverse
    )
    assert isinstance(result, ErgodicResult)
    assert bool(result.status.converged.all())
    assert_points_equal(result, references, ERGODIC_FIELDS)


def test_the_passes_of_a_game_with_one_equilibrium_agree() -> None:
    solver = ErgodicSolver(tol=1e-11)
    problem = congestion_sequence()

    forward = ContinuationSolver(solver).solve(problem)
    backward = ContinuationSolver(solver, reverse=True).solve(problem)

    # The coupling is monotone, so the equilibrium is unique, and the two
    # passes reach it from different guesses, up to the tolerance of the
    # solves.
    torch.testing.assert_close(forward.density, backward.density, rtol=0.0, atol=1e-8)
    assert not torch.equal(forward.density, backward.density)


FINITE_HORIZON_SOLVERS: dict[str, Solver[Any, Any]] = {
    "fixed_point": FixedPointSolver(tol=1e-10),
    "fixed_point_in_chunks": FixedPointSolver(tol=1e-10, chunk_size=1),
    "aitken": FixedPointSolver(tol=1e-10, relaxation=0.5, acceleration="aitken"),
    "newton": NewtonSolver(tol=1e-10),
}


@pytest.mark.parametrize("name", list(FINITE_HORIZON_SOLVERS))
@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reverse"])
def test_finite_horizon_points_equal_the_looped_solves(
    name: str, reverse: bool
) -> None:
    solver = FINITE_HORIZON_SOLVERS[name]
    instances = mean_target_instances()

    result = ContinuationSolver(solver, reverse=reverse).solve(
        batched_problem(instances)
    )

    references = looped(
        solver, [instance.problem() for instance in instances], reverse=reverse
    )
    assert isinstance(result, FiniteHorizonResult)
    assert bool(result.status.converged.all())
    assert_points_equal(result, references, FIELDS)


NETWORK_GRID = Grid(lower=-4.0, upper=8.0, size=31)
BACKLOG_COSTS = (1.0, 2.0, 4.0)


def network_arguments(backlog_cost: torch.Tensor | float) -> dict[str, Any]:
    """Return the data of a serial chain of two nodes with rationing."""
    return {
        "hamiltonian": OrderRateHamiltonian(
            1.0, 0.1, backlog_cost, dtype=torch.float64
        ),
        "grid": NETWORK_GRID,
        "volatility": 0.6,
        "network": SupplyNetwork([None, 0]),
        "rationing": True,
    }


def network_problem(backlog_cost: torch.Tensor | float) -> FiniteHorizonProblem:
    """Return the finite-horizon game on the chain, batched as the backlog cost."""
    points = NETWORK_GRID.points(dtype=torch.float64)
    return FiniteHorizonProblem(
        time_grid=TimeGrid(horizon=1.0, steps=4),
        demand=torch.tensor([[0.4], [0.7]], dtype=torch.float64),
        initial_density=gaussian_density(
            points, NETWORK_GRID.spacing, mean=3.0, deviation=1.0
        ),
        **network_arguments(backlog_cost),
    )


def ergodic_network_problem(backlog_cost: torch.Tensor | float) -> ErgodicProblem:
    """Return the stationary game on the chain, batched as the backlog cost."""
    return ErgodicProblem(
        demand=torch.tensor([0.4, 0.7], dtype=torch.float64),
        **network_arguments(backlog_cost),
    )


@pytest.mark.parametrize(
    ("solver", "factory", "fields"),
    [
        (
            GaussSeidelSolver(FixedPointSolver(tol=1e-10), tol=1e-9),
            network_problem,
            FIELDS,
        ),
        (
            GaussSeidelSolver(ErgodicSolver(tol=1e-11), tol=1e-10),
            ergodic_network_problem,
            ERGODIC_FIELDS,
        ),
    ],
    ids=["finite_horizon", "ergodic"],
)
def test_the_points_of_a_network_equal_the_looped_solves(
    solver: Solver[Any, Any],
    factory: Callable[[torch.Tensor | float], Any],
    fields: tuple[str, ...],
) -> None:
    costs = torch.tensor(BACKLOG_COSTS, dtype=torch.float64)

    result = ContinuationSolver(solver).solve(factory(costs[:, None].expand(-1, 2)))

    references = looped(solver, [factory(cost) for cost in BACKLOG_COSTS])
    assert bool(result.status.converged.all())
    assert_points_equal(result, references, fields)


@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reverse"])
@pytest.mark.parametrize("shared", [False, True], ids=["per_point", "shared"])
def test_the_first_point_starts_from_the_guess_of_the_problem(
    reverse: bool, shared: bool
) -> None:
    solver = ErgodicSolver(tol=1e-11)
    problem = congestion_sequence()
    first = len(CONGESTION_COSTS) - 1 if reverse else 0
    start = solver.solve(congestion_problem(1.0)).density
    # Only the guess of the first point is read, so the others may hold
    # anything.
    guess = torch.full((len(CONGESTION_COSTS), *start.shape), torch.nan).double()
    guess[first] = start

    result = ContinuationSolver(solver, reverse=reverse).solve(
        with_density_guess(problem, start[0] if shared else guess)
    )

    problems = [congestion_problem(cost) for cost in CONGESTION_COSTS]
    problems[first] = with_density_guess(problems[first], start)
    assert_points_equal(
        result, looped(solver, problems, reverse=reverse), ERGODIC_FIELDS
    )
    assert bool(result.status.converged.all())
    # The guess changes the first point, so it is read.
    cold = ContinuationSolver(solver, reverse=reverse).solve(problem)
    assert not torch.equal(result.density[first], cold.density[first])


def test_the_first_time_point_of_a_guess_is_not_read() -> None:
    solver = FixedPointSolver(tol=1e-10)
    instances = mean_target_instances()
    problem = batched_problem(instances)
    start = solver.solve(problem).density.flip(0)
    marked = start.clone()
    marked[..., 0, :] = torch.nan

    result = ContinuationSolver(solver).solve(with_density_guess(problem, marked))
    expected = ContinuationSolver(solver).solve(with_density_guess(problem, start))

    for name in FIELDS:
        assert torch.equal(getattr(result, name), getattr(expected, name))


def test_a_point_that_does_not_converge_is_reported_and_passed_on() -> None:
    # Newton's method and the policy iteration after it get two iterations
    # each, which solve no point of the sequence.
    solver = ErgodicSolver(max_iter=2, tol=1e-11)
    problem = congestion_sequence()

    result = ContinuationSolver(solver).solve(problem)

    references = looped(solver, [congestion_problem(cost) for cost in CONGESTION_COSTS])
    assert not bool(result.status.converged.any())
    assert bool(torch.isfinite(result.density).all())
    assert_points_equal(result, references, ERGODIC_FIELDS)


# Two passes on the game with three equilibria.

TARGETS = torch.linspace(-4.0, 4.0, 17, dtype=torch.float64)
SATURATING_SIZE = 161


@functools.cache
def passes() -> tuple[ErgodicResult, ErgodicResult]:
    """Return the forward and the reverse pass over `TARGETS`.

    A result is immutable, so the tests that read the same solves share
    them.
    """
    solver = ErgodicSolver(tol=1e-11)
    problem = saturating_target_problem(TARGETS[:, None], size=SATURATING_SIZE)
    return (
        ContinuationSolver(solver).solve(problem),
        ContinuationSolver(solver, reverse=True).solve(problem),
    )


def means(result: ErgodicResult) -> torch.Tensor:
    """Return the mean of the density of every point, shape `(K,)`."""
    grid = saturating_target_problem(0.0, size=SATURATING_SIZE).grid
    points = grid.points(dtype=torch.float64)
    mean: torch.Tensor = midpoint(points * result.density, spacing=grid.spacing)
    return mean.squeeze(-1)


def roots() -> list[list[float]]:
    """Return the means of the equilibria at every target, in increasing order."""
    return [
        sorted(
            item.mean
            for item in saturating_target_equilibria(
                target=target, **SATURATING_TARGET_GAME
            )
        )
        for target in TARGETS.tolist()
    ]


def folds() -> tuple[float, float]:
    """Return the targets of the two folds of the game."""
    return saturating_target_folds(
        **{
            name: SATURATING_TARGET_GAME[name]
            for name in (
                "deviation_cost",
                "coupling_deviation_cost",
                "amplitude",
                "steepness",
            )
        }
    )


def test_each_pass_follows_its_branch_up_to_the_fold() -> None:
    forward, backward = passes()

    # The forward pass starts on the one equilibrium of the first target
    # and stays on the lowest one, and the reverse pass stays on the
    # highest one. The error is that of the grid, of first order.
    lowest = torch.tensor([item[0] for item in roots()], dtype=torch.float64)
    highest = torch.tensor([item[-1] for item in roots()], dtype=torch.float64)
    assert bool(forward.status.converged.all())
    assert bool(backward.status.converged.all())
    torch.testing.assert_close(means(forward), lowest, rtol=0.0, atol=1e-3)
    torch.testing.assert_close(means(backward), highest, rtol=0.0, atol=1e-3)


def test_the_passes_differ_exactly_between_the_folds() -> None:
    forward, backward = passes()
    lower_fold, upper_fold = folds()

    differ = (means(backward) - means(forward)).abs() > 1e-6
    several = torch.tensor([len(item) == 3 for item in roots()])
    between = (lower_fold < TARGETS) & (upper_fold > TARGETS)

    # The folds lie between two targets, a quarter of a step away from the
    # nearest, and three equilibria exist exactly between them.
    assert torch.equal(several, between)
    assert torch.equal(differ, between)
    assert int(between.sum()) == 11
    # Between the folds the two branches are more than one unit apart, and
    # neither pass returns the middle equilibrium.
    gap = (means(backward) - means(forward))[between]
    assert float(gap.amin()) > 1.0
    middle = torch.tensor([item[1] for item in roots() if len(item) == 3])
    for found in (means(forward)[between], means(backward)[between]):
        assert float((found - middle).abs().amin()) > 0.4


def test_the_mean_increases_with_the_target_along_each_pass() -> None:
    forward, backward = passes()

    for result in passes():
        assert bool((means(result).diff() > 0.0).all())
    # Each pass jumps once, at the fold where its branch ends.
    lower_fold, upper_fold = folds()
    jump_forward = int(means(forward).diff().argmax())
    jump_backward = int(means(backward).diff().argmax())
    assert float(TARGETS[jump_forward]) < upper_fold < float(TARGETS[jump_forward + 1])
    assert (
        float(TARGETS[jump_backward]) < lower_fold < float(TARGETS[jump_backward + 1])
    )


def test_a_point_on_the_branch_of_the_point_before_takes_few_iterations() -> None:
    forward, backward = passes()
    lower_fold, upper_fold = folds()

    # Every point but the first, which has no guess, and the one after the
    # fold, where the branch of the guess has ended. The reverse pass
    # visits the points from the last one.
    after_upper = int((upper_fold > TARGETS).sum())
    before_lower = int((lower_fold > TARGETS).sum()) - 1
    for result, first, jump in (
        (forward, 0, after_upper),
        (backward, len(TARGETS) - 1, before_lower),
    ):
        continued = torch.ones(len(TARGETS), dtype=torch.bool)
        continued[first] = False
        continued[jump] = False
        iterations = result.status.num_iterations
        assert int(iterations[continued].amax()) <= 6
        assert int(iterations[jump]) > 2 * 6


def test_every_point_of_both_passes_keeps_its_mass_and_sign() -> None:
    spacing = saturating_target_problem(0.0, size=SATURATING_SIZE).grid.spacing

    for result in passes():
        mass = midpoint(result.density, spacing=spacing)
        torch.testing.assert_close(
            mass,
            torch.ones_like(mass),
            rtol=0.0,
            atol=rounding_tolerance(torch.float64),
        )
        assert bool((result.density >= 0.0).all())


def test_every_finite_horizon_point_keeps_its_mass_and_its_initial_density() -> None:
    problem = batched_problem(mean_target_instances())
    tolerance = rounding_tolerance(torch.float64)

    # Two iterations per point, so no point is converged: the invariants
    # hold for every iterate, from the density of the point before too.
    result = ContinuationSolver(FixedPointSolver(**UNROLLED)).solve(problem)

    mass = midpoint(result.density, spacing=problem.grid.spacing)
    torch.testing.assert_close(mass, torch.ones_like(mass), rtol=0.0, atol=tolerance)
    assert bool((result.density >= -tolerance).all())
    assert torch.equal(result.density[..., 0, :], problem.initial_density)
    assert not bool(result.status.converged.any())


# Batch dimensions.

COST_TABLE = torch.tensor([[0.5, 2.0, 4.0], [1.0, 3.0, 6.0]], dtype=torch.float64)


@pytest.mark.parametrize("dim", [0, 1, -1, -2])
def test_the_other_batch_dimensions_are_scenarios_followed_on_their_own(
    dim: int,
) -> None:
    solver = ErgodicSolver(**UNROLLED)
    problem = congestion_problem(COST_TABLE.unsqueeze(-1))
    along = dim % 2

    result = ContinuationSolver(solver, dim=dim).solve(problem)

    # One continuation per scenario, each over the costs of its own row or
    # column of the table.
    scenarios = COST_TABLE.unbind(1 - along)
    for name in ERGODIC_FIELDS:
        expected = torch.stack(
            [
                getattr(
                    ContinuationSolver(solver).solve(
                        congestion_problem(costs.unsqueeze(-1))
                    ),
                    name,
                )
                for costs in scenarios
            ],
            dim=1 - along,
        )
        torch.testing.assert_close(
            getattr(result, name),
            expected,
            rtol=0.0,
            atol=rounding_tolerance(torch.float64, multiple=1e5),
        )
    assert result.status.converged.shape == (2, 3)
    assert result.status.residual.shape == (2, 3)


def test_a_negative_dim_counts_from_the_last_batch_dimension() -> None:
    solver = ErgodicSolver(**UNROLLED)
    problem = congestion_problem(COST_TABLE.unsqueeze(-1))
    transposed = congestion_problem(COST_TABLE.T.unsqueeze(-1))

    last = ContinuationSolver(solver, dim=-1).solve(problem)
    second = ContinuationSolver(solver, dim=1).solve(problem)
    first = ContinuationSolver(solver, dim=0).solve(transposed)

    for name in ERGODIC_FIELDS:
        assert torch.equal(getattr(last, name), getattr(second, name))
        assert torch.equal(getattr(last, name), getattr(first, name).transpose(0, 1))
    for name in STATUS_FIELDS:
        assert torch.equal(
            getattr(last.status, name), getattr(first.status, name).transpose(0, 1)
        )


def test_a_tensor_without_the_dimension_is_shared_by_the_points() -> None:
    solver = ErgodicSolver(**UNROLLED)
    # The costs change along the first dimension and the demand along the
    # second, so each tensor has one of the two batch dimensions only.
    costs = torch.tensor([0.5, 2.0], dtype=torch.float64)
    demand = torch.tensor([0.6, 0.8, 1.0], dtype=torch.float64)

    def problem(cost: torch.Tensor, rate: torch.Tensor) -> ErgodicProblem:
        base = congestion_problem(cost)
        return ErgodicProblem(
            hamiltonian=base.hamiltonian,
            grid=base.grid,
            demand=rate,
            volatility=base.volatility,
            coupling_cost=base.coupling_cost,
        )

    result = ContinuationSolver(solver, dim=1).solve(
        problem(costs[:, None, None], demand[:, None])
    )

    assert result.density.shape[:2] == (2, 3)
    for index, cost in enumerate(costs):
        single = ContinuationSolver(solver).solve(
            problem(cost.reshape(1), demand[:, None])
        )
        torch.testing.assert_close(
            result.density[index],
            single.density,
            rtol=0.0,
            atol=rounding_tolerance(torch.float64, multiple=1e5),
        )


def test_vmap_of_a_continuation_equals_the_batched_continuation() -> None:
    solver = ErgodicSolver(**UNROLLED)

    def solve(costs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        result = ContinuationSolver(solver).solve(
            congestion_problem(costs.unsqueeze(-1))
        )
        return tuple(getattr(result, name) for name in ERGODIC_FIELDS)

    mapped = torch.func.vmap(solve)(COST_TABLE)

    batched = ContinuationSolver(solver, dim=1).solve(
        congestion_problem(COST_TABLE.unsqueeze(-1))
    )
    for name, found in zip(ERGODIC_FIELDS, mapped, strict=True):
        torch.testing.assert_close(
            found,
            getattr(batched, name),
            rtol=0.0,
            atol=rounding_tolerance(torch.float64, multiple=1e5),
        )


def test_vmap_of_a_finite_horizon_continuation_equals_the_batched_one() -> None:
    solver = FixedPointSolver(**UNROLLED)
    weights = torch.tensor([[-0.5, 0.5, 1.0], [1.0, 0.0, -1.0]], dtype=torch.float64)
    instance = replace(MEAN_TARGET, size=21, steps=4)

    def problem(weight: torch.Tensor) -> FiniteHorizonProblem:
        base = instance.problem()
        return FiniteHorizonProblem(
            hamiltonian=base.hamiltonian,
            grid=base.grid,
            time_grid=base.time_grid,
            demand=base.demand,
            volatility=base.volatility,
            initial_density=base.initial_density,
            coupling_cost=MeanTargetCouplingCost(2.0, weight, dtype=torch.float64),
        )

    def solve(weight: torch.Tensor) -> torch.Tensor:
        density: torch.Tensor = (
            ContinuationSolver(solver).solve(problem(weight.unsqueeze(-1))).density
        )
        return density

    mapped = torch.func.vmap(solve)(weights)

    batched = ContinuationSolver(solver, dim=-1).solve(problem(weights.unsqueeze(-1)))
    torch.testing.assert_close(
        mapped,
        batched.density,
        rtol=0.0,
        atol=rounding_tolerance(torch.float64, multiple=1e5),
    )


# Devices, dtypes and gradients.


def test_solve_preserves_device_and_dtype(
    device: torch.device, dtype: torch.dtype
) -> None:
    problem = congestion_sequence(dtype=dtype, device=device.type)
    tol = 1e-10 if dtype == torch.float64 else 1e-2

    result = ContinuationSolver(ErgodicSolver(tol=tol)).solve(problem)

    assert bool(result.status.converged.all())
    for name in ERGODIC_FIELDS:
        assert getattr(result, name).device.type == device.type
        assert getattr(result, name).dtype == dtype
    for name in STATUS_FIELDS:
        assert getattr(result.status, name).device.type == device.type
    assert result.status.residual.dtype == dtype


def test_finite_horizon_solve_preserves_device_and_dtype(
    device: torch.device, dtype: torch.dtype
) -> None:
    problem = batched_problem(mean_target_instances(), dtype=dtype, device=device.type)
    tol = 1e-9 if dtype == torch.float64 else 1e-2

    result = ContinuationSolver(FixedPointSolver(tol=tol)).solve(problem)

    assert bool(result.status.converged.all())
    for name in FIELDS:
        assert getattr(result, name).device.type == device.type
        assert getattr(result, name).dtype == dtype
    assert result.density.shape == (3, 1, 5, 21)
    assert result.relative_boundary_density().shape == (3, 1, 5, 2)


def test_half_precision_is_followed_in_float32(half_dtype: torch.dtype) -> None:
    half = congestion_sequence().to(half_dtype)
    reference = congestion_sequence().to(half_dtype).float()
    solver = ContinuationSolver(ErgodicSolver(tol=1e-3))

    result = solver.solve(half)
    expected = solver.solve(reference)

    # The guess passed on has the dtype of the problem, so it is rounded
    # to it between two points, as the result is.
    assert result.density.dtype == result.ergodic_constant.dtype == half_dtype
    assert bool(result.status.converged.all())
    for name in ("density", "ergodic_constant"):
        torch.testing.assert_close(
            getattr(result, name).float(),
            getattr(expected, name),
            rtol=8 * torch.finfo(half_dtype).eps,
            atol=8 * torch.finfo(half_dtype).eps,
        )


@pytest.mark.slow
def test_gradients_of_an_unrolled_continuation_are_correct() -> None:
    grid = Grid(lower=-2.5, upper=2.5, size=6)
    points = grid.points(dtype=torch.float64)
    inputs = (
        torch.tensor([[0.4], [0.6]], dtype=torch.float64, requires_grad=True),
        gaussian_density(points, grid.spacing, mean=0.4, deviation=1.0)
        .unsqueeze(0)
        .requires_grad_(),
    )

    def solve(demand: torch.Tensor, guess: torch.Tensor) -> tuple[torch.Tensor, ...]:
        problem = ErgodicProblem(
            hamiltonian=LinearQuadraticHamiltonian(1.0, 1.0, 2.0, dtype=torch.float64),
            grid=grid,
            demand=demand,
            volatility=0.6,
            coupling_cost=MeanTargetCouplingCost(2.0, 0.5, dtype=torch.float64),
            density_guess=guess,
        )
        # One iteration of each stage per point, so that a point still
        # depends on its guess.
        result = ContinuationSolver(ErgodicSolver(**ONE_ITERATION)).solve(problem)
        # The second point, which depends on every input, and the ergodic
        # constant of both.
        return (
            result.value[1],
            result.density[1],
            result.order_rate[1],
            result.ergodic_constant,
        )

    assert gradcheck(solve, inputs)
    assert gradgradcheck(solve, inputs)
    # The guess passed on is not detached: the second point depends on the
    # demand of the first one and on the guess of the problem. The value is
    # normalised to sum to zero, so the dependence is read from the ergodic
    # constant.
    *_, constant = solve(*inputs)
    by_demand, by_guess = torch.autograd.grad(constant[1].sum(), inputs)
    assert float(by_demand[0].abs()) > 1e-3
    assert float(by_guess.abs().amax()) > 1e-3


@pytest.mark.slow
def test_gradients_of_an_unrolled_finite_horizon_continuation_are_correct() -> None:
    grid = Grid(lower=-2.5, upper=2.5, size=6)
    points = grid.points(dtype=torch.float64)
    initial = gaussian_density(points, grid.spacing, mean=0.4, deviation=1.0)
    inputs = (torch.tensor([[1.5], [2.5]], dtype=torch.float64, requires_grad=True),)

    def solve(target: torch.Tensor) -> tuple[torch.Tensor, ...]:
        problem = FiniteHorizonProblem(
            hamiltonian=LinearQuadraticHamiltonian(
                1.0, 1.0, target, dtype=torch.float64
            ),
            grid=grid,
            time_grid=TimeGrid(horizon=0.25, steps=1),
            demand=0.5,
            volatility=0.6,
            initial_density=initial,
            coupling_cost=MeanTargetCouplingCost(2.0, 0.5, dtype=torch.float64),
        )
        result = ContinuationSolver(FixedPointSolver(**ONE_ITERATION)).solve(problem)
        # The value of both points at the first time point, and the density
        # and the order rate of the second point at the last ones.
        return (
            result.value[..., 0, :],
            result.density[1, :, -1],
            result.order_rate[1, :, -1],
        )

    assert gradcheck(solve, inputs)
    assert gradgradcheck(solve, inputs)
    # The second point depends on the target of the first one through the
    # density that it starts from.
    value, *_ = solve(*inputs)
    (gradient,) = torch.autograd.grad(value[1].sum(), inputs)
    assert float(gradient[0].abs()) > 1e-6


# Budgets.


def test_the_continuation_adds_no_host_sync(
    host_sync_counter: HostSyncCounter,
) -> None:
    solver = ErgodicSolver(tol=1e-11)
    problem = congestion_sequence()
    problems = [congestion_problem(cost) for cost in CONGESTION_COSTS]

    with host_sync_counter() as followed:
        ContinuationSolver(solver).solve(problem)
    with host_sync_counter() as separate:
        looped(solver, problems)
    with host_sync_counter() as unrolled:
        ContinuationSolver(ErgodicSolver(**UNROLLED)).solve(problem)

    assert followed == separate
    assert len(followed) > len(CONGESTION_COSTS)
    assert unrolled == []


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype")
def test_solve_has_no_synchronising_operator_on_a_gpu() -> None:
    problem = congestion_sequence(device="cuda")
    solver = ContinuationSolver(ErgodicSolver(**UNROLLED))
    solver.solve(problem)
    torch.cuda.synchronize()

    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        solver.solve(problem)
    finally:
        torch.cuda.set_sync_debug_mode(previous)


def test_operation_count_per_point_is_fixed(
    operation_counter: OperationCounter,
) -> None:
    solver = ErgodicSolver(**UNROLLED)
    counts = []
    for points in (2, 3, 4):
        problem = congestion_sequence(CONGESTION_COSTS[:points])
        with operation_counter() as operations:
            ContinuationSolver(solver).solve(problem)
        counts.append(len(operations))
    single = congestion_problem(CONGESTION_COSTS[0])
    guess = solver.solve(single).density
    with operation_counter() as operations:
        solver.solve(with_density_guess(single, guess))

    # A point costs its solve from a guess and the writes of its fields.
    # Reading the tensors of a point is a view.
    assert counts[1] - counts[0] == counts[2] - counts[1]
    assert counts[1] - counts[0] == len(operations) + OPERATIONS_PER_POINT


@pytest.mark.parametrize(("points", "steps"), [(3, 6), (5, 3)])
def test_peak_memory_is_the_outputs_one_density_and_one_point_solve(
    points: int, steps: int
) -> None:
    # Measured 19.9 and 27.7 trajectories of one point: the three outputs
    # of every point, the density of one point as the next guess, and 9.9
    # and 11.7 for the solve of a point.
    instances = [
        replace(MEAN_TARGET, coupling=(2.0, -1.0 + 0.1 * index), steps=steps, size=201)
        for index in range(points)
    ]
    problem = batched_problem(instances)
    solver = FixedPointSolver(**ONE_ITERATION)
    single = instances[0].problem()
    guess = solver.solve(single).density

    with MemoryRecorder() as warm:
        solver.solve(with_density_guess(single, guess))
    with MemoryRecorder() as memory:
        ContinuationSolver(solver).solve(problem)

    trajectory = 8 * (steps + 1) * problem.grid.size
    bound = warm.max_memory_allocated + (3 * points + 1.25) * trajectory
    assert memory.max_memory_allocated <= bound
    assert memory.max_memory_allocated >= 3 * points * trajectory
    assert memory.memory_allocated == 0


# Graph capture inside the wrapped solver.


@pytest.mark.gpu
def test_points_solved_with_cuda_graphs_equal_the_looped_graph_solves() -> None:
    solver = ErgodicSolver(tol=1e-10, cuda_graph=True)
    problem = congestion_sequence(device="cuda")

    result = ContinuationSolver(solver).solve(problem)

    references = looped(
        solver,
        [congestion_problem(cost, device="cuda") for cost in CONGESTION_COSTS],
    )
    assert bool(result.status.converged.all())
    assert int(result.status.num_iterations.max()) > 2
    assert_points_equal(result, references, ERGODIC_FIELDS)


@pytest.mark.gpu
def test_a_continuation_with_cuda_graphs_differs_from_the_eager_one_by_rounding() -> (
    None
):
    problem = congestion_sequence(device="cuda")

    graph = ContinuationSolver(ErgodicSolver(tol=1e-10, cuda_graph=True)).solve(problem)
    eager = ContinuationSolver(ErgodicSolver(tol=1e-10)).solve(problem)

    assert bool(graph.status.converged.all())
    for name in ERGODIC_FIELDS:
        torch.testing.assert_close(
            getattr(graph, name), getattr(eager, name), rtol=0.0, atol=1e-8
        )


# Arguments.


@pytest.mark.parametrize(
    ("arguments", "match"),
    [
        ({"solver": "fixed_point"}, "solver"),
        ({"solver": torch.nn.Identity()}, "solver"),
        ({"dim": 1.0}, "dim"),
        ({"dim": True}, "dim"),
        ({"dim": torch.tensor(0)}, "dim"),
        ({"reverse": 1}, "reverse"),
        ({"reverse": None}, "reverse"),
    ],
)
def test_options_are_validated(arguments: dict[str, Any], match: str) -> None:
    options: dict[str, Any] = {"solver": ErgodicSolver(), **arguments}
    solver = options.pop("solver")

    with pytest.raises(TypeError, match=match):
        ContinuationSolver(solver, **options)


@pytest.mark.parametrize("dim", [1, -2, 5])
def test_a_dim_outside_the_batch_shape_is_rejected(dim: int) -> None:
    problem = congestion_sequence()

    with pytest.raises(IndexError, match=r"batch shape is \(4,\)"):
        ContinuationSolver(ErgodicSolver(), dim=dim).solve(problem)


@pytest.mark.parametrize("dim", [0, -1])
def test_a_problem_without_batch_dimension_is_rejected(dim: int) -> None:
    with pytest.raises(IndexError, match=r"batch shape is \(\)"):
        ContinuationSolver(ErgodicSolver(), dim=dim).solve(congestion_problem(2.0))


def test_an_empty_batch_dimension_is_rejected() -> None:
    problem = congestion_problem(torch.zeros(0, 1, dtype=torch.float64))

    with pytest.raises(ValueError, match="empty"):
        ContinuationSolver(ErgodicSolver()).solve(problem)


def test_a_problem_of_another_type_is_rejected() -> None:
    solver: Any = ContinuationSolver(ErgodicSolver())

    with pytest.raises(TypeError, match="FiniteHorizonProblem or an ErgodicProblem"):
        solver.solve(torch.ones(3))


def test_a_problem_that_the_wrapped_solver_does_not_solve_is_rejected_by_it() -> None:
    solver: Any = ContinuationSolver(ErgodicSolver())

    with pytest.raises(TypeError, match="ErgodicProblem"):
        solver.solve(batched_problem(mean_target_instances()))


def test_repr_shows_the_options_and_the_wrapped_solver() -> None:
    solver = ContinuationSolver(ErgodicSolver(max_iter=7), dim=-1, reverse=True)

    assert repr(solver) == (
        "ContinuationSolver(\n"
        "  dim=-1, reverse=True\n"
        "  (solver): ErgodicSolver(max_iter=7, tol=1e-08, check_interval=1, "
        "cuda_graph=False, validate=False)\n"
        ")"
    )
    assert "dim=0, reverse=False" in repr(ContinuationSolver(ErgodicSolver()))


def test_the_wrapped_solver_is_the_one_given() -> None:
    wrapped = NewtonSolver()

    solver = ContinuationSolver(wrapped)

    assert solver.solver is wrapped
    assert list(solver.children()) == [wrapped]
