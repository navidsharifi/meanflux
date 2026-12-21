r"""Data of the solver figure.

The figure shows `meanflux.FixedPointSolver` on the mean-target game of the
coupling figure, over the horizon 2. For each relaxation $\omega$ one
batched solve covers every weight $\theta$ of the mean, and the figure
records how many iterations each scenario needed to bring the residual of
the discrete system below $10^{-10}$, or that it did not within the budget.
A last solve chooses the relaxation of every scenario by Aitken's rule.
For each $\theta$ it also records the mean inventory of the solved density
next to the mean of the closed form of `tests.oracles`.

A second figure counts the tensor operations of one iteration on the
workload of the solver benchmark, 64 scenarios on 201 points and 10 steps,
split by where they are spent. On a GPU every operation is at least one
kernel launch, and a solve captured in a CUDA graph replays all of them
with one launch. The counts depend on the shapes and the device type only.

A third figure solves the same workload in chunks of scenarios, and
records the peak memory of the tensors a solve allocates, in trajectories
of one scenario, next to its tensor operations. The peak depends on the
shapes only, so the CPU of the docs build measures what a GPU would hold.
The operations also depend on the reduction levels that the tridiagonal
solver picks from the number of CPU threads.

A fourth figure refines the grid of the mean-target game with
$\Delta t = h / 2$ and records the largest errors against the Gaussian
equilibrium of `tests.oracles`, the observed order of convergence between
successive grids, the drift of the mass and the smallest density.

A fifth figure follows the residual of the discrete system over the
iterations of `meanflux.NewtonSolver` and of the three modes of
`FixedPointSolver`, on the inventory game with a congestion cost that
grows from scenario to scenario. A solver returns the residual of its last
iterate only, so the history comes from solves with a growing budget of
iterations, each batched over the congestion costs.
"""

import itertools
import math
from dataclasses import replace
from typing import Any, Literal

import torch

from meanflux import (
    FiniteHorizonProblem,
    FiniteHorizonResult,
    FixedPointSolver,
    NewtonSolver,
)
from meanflux.core import Solver
from meanflux.numerics import (
    fokker_planck_step,
    hjb_step,
    midpoint,
    one_sided_differences,
    solve_tridiagonal,
)
from tests.instances import (
    CONGESTION,
    MEAN_TARGET,
    MEAN_TARGET_GAME,
    batched_problem,
)
from tests.oracles import linear_quadratic_equilibrium
from tools.operations import MemoryRecorder, OperationRecorder

__all__ = [
    "benchmark_problem",
    "chunks",
    "column",
    "convergence",
    "figure",
    "launches",
    "observed_orders",
    "residuals",
]

_MEAN_WEIGHTS = (-2.0, -1.0, 0.0, 0.5, 1.0)
_GAME = replace(MEAN_TARGET, horizon=2.0, steps=10, size=57)
_RELAXATIONS = (1.0, 0.75, 0.5)
_MAX_ITER = 60
_TOL = 1e-10
_NEWTON_ITERATIONS = 8
_DIGITS = 4
_LAUNCH_SCENARIOS = 64
_LAUNCH_GAME = replace(MEAN_TARGET, size=201, steps=10)
_CHUNK_SIZES = (64, 32, 16, 8)
_REFINEMENTS = ((71, 10), (141, 20), (281, 40), (561, 80))
_BULK = (-2.5, 4.0)
_CONGESTION_COSTS = (2.0, 8.0, 32.0)
# Budgets of iterations at which the residual is recorded, per kind of
# solver. Newton's method is followed at every iteration.
_RESIDUAL_COUNTS: dict[str, tuple[int, ...]] = {
    "NewtonSolver": tuple(range(1, 11)),
    "FixedPointSolver": (1, 2, 3, 4, 6, 8, 12, 16, 24, 32),
}
_RESIDUAL_LEVEL = 1e-10


def _problem() -> FiniteHorizonProblem:
    """Return the game with one scenario per weight of the mean."""
    deviation_cost = MEAN_TARGET_GAME["coupling_deviation_cost"]
    return batched_problem(
        [replace(_GAME, coupling=(deviation_cost, weight)) for weight in _MEAN_WEIGHTS]
    )


def column(
    relaxation: float, *, acceleration: Literal["aitken"] | None = None
) -> dict[str, Any]:
    r"""Solve every scenario with one relaxation.

    Args:
        relaxation: Relaxation $\omega$ of the solver, that of the first
            iteration with an acceleration.
        acceleration: Acceleration of the solver.

    Returns:
        $\omega$, the acceleration, and per weight of the mean whether the
        solve converged, its number of iterations, its final residual and
        the mean inventory at every time point.
    """
    result = FixedPointSolver(
        relaxation=relaxation,
        acceleration=acceleration,
        max_iter=_MAX_ITER,
        tol=_TOL,
        newton_iterations=_NEWTON_ITERATIONS,
    ).solve(_problem())
    grid = _GAME.grid
    points = grid.points(dtype=torch.float64)
    mean = midpoint(points * result.density[:, 0], spacing=grid.spacing)
    status = result.status
    return {
        "relaxation": relaxation,
        "acceleration": acceleration,
        "converged": status.converged.tolist(),
        "iterations": status.num_iterations.tolist(),
        "residual": [float(f"{value:.2e}") for value in status.residual.tolist()],
        "mean": [[round(value, _DIGITS) for value in row] for row in mean.tolist()],
    }


def _operations(call: Any) -> int:
    """Return the number of tensor operations of `call()`."""
    with OperationRecorder() as recorder:
        call()
    return len(recorder.names)


def benchmark_problem(scenarios: int, *, size: int, steps: int) -> FiniteHorizonProblem:
    """Return the mean-target game with one scenario per weight of the mean.

    The weights are spread evenly over $[-1, 1]$. With 64 scenarios, 201
    points and 10 steps it is the workload of the solver benchmark.

    Args:
        scenarios: Number of scenarios, at least 2.
        size: Number of grid points.
        steps: Number of time steps.

    Returns:
        The batched problem, of batch shape `(scenarios,)`, on the CPU.
    """
    deviation_cost = MEAN_TARGET_GAME["coupling_deviation_cost"]
    weights = torch.linspace(-1.0, 1.0, scenarios).tolist()
    game = replace(MEAN_TARGET, size=size, steps=steps)
    return batched_problem(
        [replace(game, coupling=(deviation_cost, w)) for w in weights]
    )


def _launch_problem() -> FiniteHorizonProblem:
    """Return the workload of the solver benchmark."""
    return benchmark_problem(
        _LAUNCH_SCENARIOS, size=_LAUNCH_GAME.size, steps=_LAUNCH_GAME.steps
    )


def launches() -> dict[str, Any]:
    """Count the tensor operations of one iteration of the solver, by part.

    Returns:
        The shape of the workload, the Newton iterations of an HJB step, the
        operations of one iteration in total, and one part per stage: the
        tridiagonal solves, the Hamiltonian and the rest of the Newton
        iterations of the HJB steps, the Fokker-Planck steps, and the
        coupling cost, the update and the residual.
    """
    problem = _launch_problem()
    solver = FixedPointSolver(max_iter=1, tol=1e-300, check_interval=2)
    newton = solver.newton_iterations
    steps = _LAUNCH_GAME.steps
    per_iteration = _operations(
        lambda: FixedPointSolver(max_iter=2, tol=1e-300, check_interval=3).solve(
            problem
        )
    ) - _operations(lambda: solver.solve(problem))
    grid = problem.grid
    shape = (_LAUNCH_SCENARIOS, 1, grid.size)
    value = (0.1 * grid.points(dtype=torch.float64) ** 2).expand(shape)
    density = torch.ones(shape, dtype=torch.float64)
    options: dict[str, Any] = {
        "hamiltonian": problem.hamiltonian,
        "demand": problem.demand[..., 0],
        "diffusion": 0.5 * problem.volatility**2,
        "step_size": problem.time_grid.step_size,
        "spacing": grid.spacing,
    }
    cost = problem.hamiltonian.running_cost(grid).expand(shape)
    hjb = _operations(
        lambda: hjb_step(value, cost, newton_iterations=newton, **options)
    )
    fokker_planck = _operations(lambda: fokker_planck_step(density, value, **options))
    off = torch.full(shape, -0.1, dtype=torch.float64)
    diagonal = torch.full(shape, 1.2, dtype=torch.float64)
    tridiagonal = _operations(lambda: solve_tridiagonal(off, diagonal, off, density))
    forward, backward = one_sided_differences(value, spacing=grid.spacing)
    hamiltonian = _operations(
        lambda: problem.hamiltonian.numerical_hamiltonian_and_drifts(
            forward, backward, problem.demand[..., 0]
        )
    )
    newton_parts = steps * newton
    parts = [
        ("tridiagonal", "HJB steps, tridiagonal solves", newton_parts * tridiagonal),
        ("hamiltonian", "HJB steps, numerical Hamiltonian", newton_parts * hamiltonian),
        (
            "newton",
            "HJB steps, rest of Newton",
            steps * hjb - newton_parts * (tridiagonal + hamiltonian),
        ),
        ("fokker_planck", "Fokker-Planck steps", steps * fokker_planck),
        (
            "rest",
            "coupling, update, residual",
            per_iteration - steps * (hjb + fokker_planck),
        ),
    ]
    return {
        "scenarios": _LAUNCH_SCENARIOS,
        "size": grid.size,
        "steps": steps,
        "newton_iterations": newton,
        "per_iteration": per_iteration,
        "parts": [
            {"key": key, "label": label, "operations": count}
            for key, label, count in parts
        ],
    }


def chunks() -> dict[str, Any]:
    """Measure the peak memory and the operations of a solve in chunks.

    Each solve runs the first sweeps and one iteration, which reaches the
    peak of every later iteration.

    Returns:
        The shape of the workload, the bytes of one trajectory of one
        scenario, and per chunk size the number of chunks, the peak memory
        in trajectories of one scenario and the tensor operations.
    """
    problem = _launch_problem()
    grid = problem.grid
    trajectory = (
        problem.initial_density.element_size() * problem.time_grid.size * grid.size
    )
    rows = []
    for chunk_size in _CHUNK_SIZES:
        solver = FixedPointSolver(
            max_iter=1, tol=1e-300, check_interval=2, chunk_size=chunk_size
        )
        with MemoryRecorder() as memory, OperationRecorder() as operations:
            solver.solve(problem)
        rows.append(
            {
                "chunk_size": chunk_size,
                "chunks": -(-_LAUNCH_SCENARIOS // chunk_size),
                "peak": round(memory.max_memory_allocated / trajectory, 1),
                "operations": len(operations.names),
            }
        )
    return {
        "scenarios": _LAUNCH_SCENARIOS,
        "size": grid.size,
        "steps": _LAUNCH_GAME.steps,
        "trajectory_bytes": trajectory,
        "rows": rows,
    }


def _refinement(size: int, steps: int) -> dict[str, Any]:
    """Solve the mean-target game on one grid and compare it with the closed form."""
    game = replace(MEAN_TARGET, size=size, steps=steps)
    grid = game.grid
    result = FixedPointSolver(tol=_TOL).solve(game.problem())
    solution = linear_quadratic_equilibrium(
        horizon=game.horizon, steps=steps, **MEAN_TARGET_GAME
    )
    errors = solution.errors(
        result.value[0],
        result.density[0],
        result.order_rate[0],
        points=grid.points(dtype=torch.float64),
        spacing=grid.spacing,
        ordering_cost=MEAN_TARGET_GAME["ordering_cost"],
        bulk=_BULK,
    )
    mass = midpoint(result.density[0], spacing=grid.spacing)
    return {
        "size": size,
        "steps": steps,
        "spacing": grid.spacing,
        "step_size": game.time_grid.step_size,
        "converged": bool(result.status.converged),
        "iterations": int(result.status.num_iterations),
        "errors": {name: float(f"{error:.3e}") for name, error in errors.items()},
        "mass_drift": float(f"{float((mass - mass[0]).abs().max()):.1e}"),
        "min_density": float(f"{float(result.density.min()):.1e}"),
    }


def observed_orders(rows: list[dict[str, Any]]) -> dict[str, list[float]]:
    r"""Return the observed orders of convergence between successive grids.

    Args:
        rows: One record per grid, from the coarsest to the finest, each
            with its `spacing` and its `errors` by quantity.

    Returns:
        Per quantity the orders $\log(e_k / e_{k+1}) / \log(h_k / h_{k+1})$,
        rounded to two decimals.
    """
    return {
        name: [
            round(
                math.log(coarse["errors"][name] / fine["errors"][name])
                / math.log(coarse["spacing"] / fine["spacing"]),
                2,
            )
            for coarse, fine in itertools.pairwise(rows)
        ]
        for name in rows[0]["errors"]
    }


def convergence() -> dict[str, Any]:
    r"""Measure the errors against the closed form under grid refinement.

    Returns:
        The horizon, the interval of the grid and the bulk where the value
        and the order rate are compared, one row per grid, and per quantity
        the observed orders $\log(e_k / e_{k+1}) / \log(h_k / h_{k+1})$
        between successive grids.
    """
    rows = [_refinement(size, steps) for size, steps in _REFINEMENTS]
    grid = MEAN_TARGET.grid
    return {
        "horizon": MEAN_TARGET.horizon,
        "lower": grid.lower,
        "upper": grid.upper,
        "bulk": list(_BULK),
        "rows": rows,
        "orders": observed_orders(rows),
    }


def _unrolled(
    solver: str, count: int, options: dict[str, Any]
) -> Solver[FiniteHorizonProblem, FiniteHorizonResult]:
    """Return a solver that runs `count` iterations and never reads its flags."""
    budget: dict[str, Any] = {
        "max_iter": count,
        "tol": 1e-300,
        "check_interval": count + 1,
    }
    if solver == "NewtonSolver":
        return NewtonSolver(**budget, **options)
    return FixedPointSolver(**budget, **options)


def _residual_history(
    problem: FiniteHorizonProblem, solver: str, options: dict[str, Any]
) -> dict[str, Any]:
    """Return the residual of every scenario of `problem` after each budget."""
    counts = _RESIDUAL_COUNTS[solver]
    history = [
        _unrolled(solver, count, options).solve(problem).status.residual.tolist()
        for count in counts
    ]
    return {
        "solver": solver,
        "relaxation": options.get("relaxation", 1.0),
        "acceleration": options.get("acceleration"),
        "operations": _operations(lambda: _unrolled(solver, 2, options).solve(problem))
        - _operations(lambda: _unrolled(solver, 1, options).solve(problem)),
        "iterations": list(counts),
        "residual": [[float(f"{value:.2e}") for value in row] for row in history],
    }


def residuals() -> dict[str, Any]:
    r"""Follow the residual of the discrete system over the iterations.

    Every solve stops at its budget of iterations and never reads its
    flags, with the default options of its solver otherwise. Both solvers
    report the largest absolute value of the discrete equations, in units
    per time.

    Returns:
        The shape of the game, its congestion costs $\beta$, the level a
        solve is asked to reach, and one series per solver and mode: the
        solver, its relaxation and acceleration, the tensor operations of
        one iteration, the budgets of iterations, and per budget the
        residual of every congestion cost.
    """
    game = CONGESTION
    problem = batched_problem(
        [replace(game, coupling=cost) for cost in _CONGESTION_COSTS]
    )
    modes: list[tuple[str, dict[str, Any]]] = [
        ("NewtonSolver", {}),
        ("FixedPointSolver", {}),
        ("FixedPointSolver", {"relaxation": 0.5}),
        ("FixedPointSolver", {"acceleration": "aitken"}),
    ]
    return {
        "size": game.size,
        "steps": game.steps,
        "horizon": game.horizon,
        "congestion_costs": list(_CONGESTION_COSTS),
        "level": _RESIDUAL_LEVEL,
        "series": [
            _residual_history(problem, solver, options) for solver, options in modes
        ],
    }


def figure() -> dict[str, Any]:
    """Return the data of the solver figure.

    Returns:
        The time points, the weights of the mean, the options of the solver,
        one column per relaxation and one for Aitken's rule, the exact mean
        per weight, the
        operations of one iteration by part (`launches`), and the memory and
        operations of a solve in chunks (`chunks`), the errors under grid
        refinement (`convergence`), and the residual over the iterations of
        every solver (`residuals`).
    """
    exact = [
        linear_quadratic_equilibrium(
            horizon=_GAME.horizon,
            steps=_GAME.steps,
            **{**MEAN_TARGET_GAME, "mean_weight": weight},
        ).mean.tolist()
        for weight in _MEAN_WEIGHTS
    ]
    return {
        "times": [
            round(value, _DIGITS)
            for value in _GAME.time_grid.times(dtype=torch.float64).tolist()
        ],
        "mean_weights": list(_MEAN_WEIGHTS),
        "tol": _TOL,
        "max_iter": _MAX_ITER,
        "columns": [
            *(column(relaxation) for relaxation in _RELAXATIONS),
            column(1.0, acceleration="aitken"),
        ],
        "exact_mean": [[round(value, _DIGITS) for value in row] for row in exact],
        "launches": launches(),
        "chunks": chunks(),
        "convergence": convergence(),
        "residuals": residuals(),
    }
