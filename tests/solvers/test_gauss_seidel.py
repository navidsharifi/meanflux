"""Tests for `meanflux.solvers.gauss_seidel`.

The finite-horizon network is checked against a solve node by node and
against the public couplings `order_flow` and `fill_factor`. The ergodic
network is checked in the same two ways, against the closed form of its
couplings in `tests/oracles.py`, and as a stationary solution of the
finite-horizon network. The finite-horizon network with rationing is also
compared with a Monte Carlo simulation of finitely many firms per node, and
the rate at which the firms approach it is fitted over their number.
"""

import functools
import math
from collections.abc import Sequence
from typing import Any

import pytest
import torch
from torch import nn
from torch.autograd import gradcheck, gradgradcheck

from meanflux import (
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
from meanflux.coupling import fill_factor, order_flow
from meanflux.numerics import lower_partial_moment, midpoint
from tests.fixture_types import HostSyncCounter, OperationCounter
from tests.instances import strong_rationing_problem, with_density_guess
from tests.oracles import (
    FirmSimulation,
    gaussian_density,
    node_levels,
    sequential_network_solution,
    simulate_firms,
    stationary_network_couplings,
)
from tests.tolerances import confidence_band, rounding_tolerance

GRID = Grid(lower=-4.0, upper=8.0, size=41)
TIME_GRID = TimeGrid(horizon=1.5, steps=6)
# The residual of a node solve stops falling near 5e-11 on the steepest
# games here, with four Newton iterations per step, so the tolerances stay
# twenty times above it.
NODE_SOLVER = FixedPointSolver(tol=1e-9)
SOLVER = GaussSeidelSolver(NODE_SOLVER, tol=1e-9)

# The labels are not in level order in "tree", whose root is node 1, so the
# solver has to place every level by its labels.
NETWORKS: dict[str, list[int | None]] = {
    "serial": [None, 0, 1],
    "distribution": [None, 0, 0, 0],
    "tree": [1, None, 1, 0, 3],
}
NETWORK_IDS = list(NETWORKS)

# A solve with a fixed number of sweeps and node iterations: no flag is read.
UNROLLED_NODES = FixedPointSolver(max_iter=2, tol=1e-300, check_interval=5)
UNROLLED: dict[str, Any] = {"max_iter": 2, "tol": 1e-300, "check_interval": 5}

# Operations of one sweep of a serial chain of 3 nodes on top of its three
# node solves (see `test_operation_count_per_sweep_is_fixed`).
OPERATIONS_PER_SWEEP = 138


def initial_density(
    dtype: torch.dtype = torch.float64, device: torch.device | str = "cpu"
) -> torch.Tensor:
    """Return a normal density around 3 units, of mass one on `GRID`."""
    points = GRID.points(dtype=dtype, device=device)
    return gaussian_density(points, GRID.spacing, mean=3.0, deviation=1.0)


def coefficients(count: int) -> dict[str, torch.Tensor]:
    """Return coefficients that differ from node to node, shape `(count,)`."""
    nodes = torch.arange(count, dtype=torch.float64)
    return {
        "holding_cost": 0.1 + 0.05 * nodes,
        "backlog_cost": 1.0 + 0.5 * nodes,
        "demand": 0.4 + 0.3 * nodes,
        "volatility": 0.6 + 0.1 * nodes,
        "population_weight": 1.0 + 0.25 * nodes,
    }


def network_problem(
    supplier: list[int | None],
    *,
    coupled: bool = False,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    **changes: Any,
) -> FiniteHorizonProblem:
    """Return a game on the network of `supplier`, arguments replaced by `changes`."""
    options: dict[str, Any] = {"dtype": dtype, "device": device}
    values = {
        name: tensor.to(**options)
        for name, tensor in coefficients(len(supplier)).items()
    }
    arguments: dict[str, Any] = {
        "hamiltonian": OrderRateHamiltonian(
            1.0, values["holding_cost"], values["backlog_cost"], **options
        ),
        "grid": GRID,
        "time_grid": TIME_GRID,
        "demand": values["demand"].unsqueeze(-1),
        "volatility": values["volatility"],
        "initial_density": initial_density(dtype, device),
        "coupling_cost": LocalCouplingCost(0.5, **options) if coupled else None,
        "network": SupplyNetwork(supplier, device=device),
        "population_weight": values["population_weight"],
    }
    arguments.update(changes)
    return FiniteHorizonProblem(**arguments)


def independent_problem(
    problem: FiniteHorizonProblem, demand: torch.Tensor, fill: torch.Tensor
) -> FiniteHorizonProblem:
    """Return the nodes of `problem` without the network, with the given paths."""
    return FiniteHorizonProblem(
        hamiltonian=problem.hamiltonian,
        grid=problem.grid,
        time_grid=problem.time_grid,
        demand=demand,
        volatility=problem.volatility,
        initial_density=problem.initial_density.expand(problem.num_nodes, -1),
        terminal_cost=problem.terminal_cost,
        coupling_cost=problem.coupling_cost,
        fill_factor=fill,
    )


@functools.cache
def solution(network: str, *, rationing: bool = True) -> FiniteHorizonResult:
    """Return the solve of `SOLVER` on a named network without coupling cost.

    A result is immutable, so the tests that read the same solve share it.
    """
    return SOLVER.solve(network_problem(NETWORKS[network], rationing=rationing))


def couplings(
    problem: FiniteHorizonProblem, density: torch.Tensor, order_rate: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the demand and the fill factor of a solution, by the public functions.

    Time point $n$ pairs the order rate at $t_n$ with the density at
    $t_{n+1}$, the last one both at $T$.
    """
    network = problem.network
    assert network is not None
    later = torch.cat([density[..., 1:, :], density[..., -1:, :]], dim=-2)
    flow = order_flow(
        order_rate.movedim(-2, 0),
        later.movedim(-2, 0),
        network=network,
        grid=problem.grid,
        population_weight=problem.population_weight,
    ).movedim(0, -1)
    supplied = fill_factor(
        later.movedim(-2, 0), network=network, grid=problem.grid
    ).movedim(0, -1)
    if not problem.rationing:
        supplied = torch.ones_like(supplied)
    return problem.demand + flow, problem.fill_factor * supplied


# Agreement with the sequential solve and the couplings.


@pytest.mark.parametrize("supplier", NETWORKS.values(), ids=NETWORK_IDS)
def test_without_rationing_one_sweep_solves_the_network_from_the_leaves_up(
    supplier: list[int | None],
) -> None:
    # The given fill factor stays as it is without rationing.
    problem = network_problem(supplier, coupled=True, rationing=False, fill_factor=0.9)
    values = coefficients(len(supplier))

    def solve_node(node: int, orders: torch.Tensor) -> tuple[torch.Tensor, ...]:
        alone = FiniteHorizonProblem(
            hamiltonian=OrderRateHamiltonian(
                1.0,
                values["holding_cost"][node : node + 1],
                values["backlog_cost"][node : node + 1],
                dtype=torch.float64,
            ),
            grid=GRID,
            time_grid=TIME_GRID,
            demand=(values["demand"][node] + orders).reshape(1, -1),
            volatility=values["volatility"][node : node + 1],
            initial_density=initial_density(),
            coupling_cost=LocalCouplingCost(0.5, dtype=torch.float64),
            fill_factor=0.9,
        )
        result = NODE_SOLVER.solve(alone)
        return result.value[0], result.density[0], result.order_rate[0]

    result = SOLVER.solve(problem)
    expected = sequential_network_solution(
        supplier,
        solve_node,
        population_weight=values["population_weight"].tolist(),
        spacing=GRID.spacing,
    )

    assert bool(result.status.converged)
    assert int(result.status.num_iterations) == 1
    assert float(result.status.residual) == 0.0
    for node, fields in enumerate(expected):
        for name, field in zip(("value", "density", "order_rate"), fields, strict=True):
            torch.testing.assert_close(
                getattr(result, name)[node],
                field,
                rtol=0.0,
                atol=1e-8,
                msg=f"{name} of node {node}",
            )


@pytest.mark.parametrize(
    ("supplier", "coupled"),
    [(supplier, False) for supplier in NETWORKS.values()]
    + [(NETWORKS["serial"], True)],
    ids=[*NETWORK_IDS, "serial-coupled"],
)
def test_the_solution_with_rationing_is_a_fixed_point_of_the_couplings(
    supplier: list[int | None], coupled: bool
) -> None:
    # The nodes solved alone, with the demand and the fill factor that
    # `order_flow` and `fill_factor` give for the solution, return it.
    problem = network_problem(supplier, coupled=coupled, fill_factor=0.95)
    root = supplier.index(None)
    others = [node for node in range(len(supplier)) if node != root]

    result = SOLVER.solve(problem)
    demand, fill = couplings(problem, result.density, result.order_rate)
    alone = NODE_SOLVER.solve(independent_problem(problem, demand, fill))

    assert bool(result.status.converged)
    assert int(result.status.num_iterations) > 1
    assert float(result.status.residual) < 1e-9
    assert bool((fill[others] < 0.95).all())
    torch.testing.assert_close(fill[root], torch.full_like(fill[root], 0.95))
    for name in ("value", "density", "order_rate"):
        torch.testing.assert_close(
            getattr(alone, name), getattr(result, name), rtol=0.0, atol=1e-7, msg=name
        )


@pytest.mark.parametrize("network", NETWORK_IDS)
def test_every_density_keeps_its_mass_and_sign(network: str) -> None:
    result = solution(network)

    mass = midpoint(result.density, spacing=GRID.spacing)
    torch.testing.assert_close(
        mass, torch.ones_like(mass), rtol=0.0, atol=rounding_tolerance(torch.float64)
    )
    assert bool((result.density >= 0).all())
    assert bool((result.order_rate >= 0).all())


def test_damping_reduces_sweeps_under_strong_rationing() -> None:
    problem = strong_rationing_problem()
    nodes = FixedPointSolver(max_iter=1, tol=1e-8, newton_iterations=6)
    tol = 1e-6
    plain = GaussSeidelSolver(nodes, tol=tol).solve(problem)
    assert bool(plain.status.converged)

    # Plain, fixed and adaptive sweeps took 46, 22 and 20 iterations.
    # Allow for rounding in the stopping sweep on different platforms.
    for solver in (
        GaussSeidelSolver(nodes, tol=tol, relaxation=0.6),
        GaussSeidelSolver(nodes, tol=tol, acceleration="aitken"),
    ):
        result = solver.solve(problem)
        assert bool(result.status.converged)
        assert float(result.status.residual) <= tol
        assert int(result.status.num_iterations) < int(plain.status.num_iterations)
        torch.testing.assert_close(result.density, plain.density, rtol=0.0, atol=2e-5)
        # Check the equations at the returned solution's own orders and fills.
        demand, fill = couplings(problem, result.density, result.order_rate)
        assert float(fill.min()) < 0.2
        reference = nodes.solve(independent_problem(problem, demand, fill))
        assert bool(reference.status.converged)
        for name in ("value", "density", "order_rate"):
            torch.testing.assert_close(
                getattr(result, name), getattr(reference, name), rtol=0.0, atol=2e-5
            )


def test_damping_does_not_reduce_the_reported_fill_gap() -> None:
    problem = network_problem(NETWORKS["serial"])
    plain = GaussSeidelSolver(NODE_SOLVER, max_iter=1).solve(problem)
    damped = GaussSeidelSolver(NODE_SOLVER, max_iter=1, relaxation=1e-10).solve(problem)
    assert not bool(damped.status.converged)
    assert torch.equal(damped.status.residual, plain.status.residual)


def test_without_rationing_relaxation_keeps_the_one_sweep_solution() -> None:
    problem = network_problem(NETWORKS["serial"], rationing=False)
    result = GaussSeidelSolver(
        NODE_SOLVER, relaxation=0.3, acceleration="aitken"
    ).solve(problem)
    assert int(result.status.num_iterations) == 1
    assert float(result.status.residual) == 0.0
    assert torch.equal(result.density, SOLVER.solve(problem).density)


def test_rationing_raises_the_value_of_the_leaves() -> None:
    # Without a coupling cost the value of a leaf depends on its own fill
    # factor only, and a smaller fill factor gives a smaller Hamiltonian.
    supplier = NETWORKS["tree"]
    leaves = [node for node in range(len(supplier)) if node not in supplier]

    rationed = solution("tree")
    free = solution("tree", rationing=False)

    gap = rationed.value[leaves] - free.value[leaves]
    assert bool((gap >= -rounding_tolerance(torch.float64)).all())
    assert float(gap.amax()) > 1e-3


def test_the_first_sweep_is_the_solve_without_rationing() -> None:
    supplier = NETWORKS["tree"]

    first = GaussSeidelSolver(NODE_SOLVER, max_iter=1).solve(network_problem(supplier))
    free = solution("tree", rationing=False)

    assert not bool(first.status.converged)
    assert float(first.status.residual) > 1e-3
    for name in ("value", "density", "order_rate"):
        assert torch.equal(getattr(first, name), getattr(free, name)), name


def test_a_network_of_one_node_equals_its_node_solve() -> None:
    problem = network_problem([None])
    alone = NODE_SOLVER.solve(
        independent_problem(problem, problem.demand, problem.fill_factor)
    )

    result = SOLVER.solve(problem)

    assert int(result.status.num_iterations) == 1
    for name in ("value", "density", "order_rate"):
        assert torch.equal(getattr(result, name), getattr(alone, name)), name


# Convergence.


def test_a_node_solver_that_does_not_converge_leaves_the_network_unconverged() -> None:
    # With a coupling cost one node iteration does not solve a node.
    solver = GaussSeidelSolver(FixedPointSolver(max_iter=1), max_iter=3)

    status = solver.solve(network_problem(NETWORKS["serial"], coupled=True)).status

    assert not bool(status.converged)
    assert math.isinf(float(status.residual))
    assert int(status.num_iterations) == 3


def test_too_few_sweeps_leave_the_network_unconverged() -> None:
    status = (
        GaussSeidelSolver(NODE_SOLVER, max_iter=2, tol=1e-9)
        .solve(network_problem(NETWORKS["serial"]))
        .status
    )

    assert not bool(status.converged)
    assert 1e-9 < float(status.residual) < 1.0
    assert int(status.num_iterations) == 2


def test_check_interval_does_not_change_the_result() -> None:
    every = solution("tree")
    rarely = GaussSeidelSolver(NODE_SOLVER, tol=1e-9, check_interval=4).solve(
        network_problem(NETWORKS["tree"])
    )

    assert torch.equal(rarely.status.num_iterations, every.status.num_iterations)
    for name in ("value", "density", "order_rate"):
        assert torch.equal(getattr(rarely, name), getattr(every, name)), name


# Batches, transforms, devices and dtypes.


def test_batched_scenarios_equal_looped_solves() -> None:
    # The scenarios ration differently, so they converge after different
    # numbers of sweeps, and the first one is frozen while the others run.
    supplier = NETWORKS["tree"]
    backlog = coefficients(len(supplier))["backlog_cost"]
    scales = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)

    def problem(backlog_cost: torch.Tensor) -> FiniteHorizonProblem:
        return network_problem(
            supplier,
            hamiltonian=OrderRateHamiltonian(
                1.0, 0.1, backlog_cost, dtype=torch.float64
            ),
        )

    batched = SOLVER.solve(problem(scales[:, None] * backlog))

    counts = batched.status.num_iterations.tolist()
    assert len(set(counts)) > 1
    for index, scale in enumerate(scales):
        alone = SOLVER.solve(problem(scale * backlog))
        assert int(alone.status.num_iterations) == counts[index]
        for name in ("value", "density", "order_rate"):
            torch.testing.assert_close(
                getattr(batched, name)[index],
                getattr(alone, name),
                rtol=rounding_tolerance(torch.float64),
                atol=rounding_tolerance(torch.float64),
                msg=f"{name} of scenario {index}",
            )


def test_vmap_equals_the_batched_solve() -> None:
    supplier = NETWORKS["serial"]
    weights = torch.tensor([0.5, 1.5], dtype=torch.float64)
    solver = GaussSeidelSolver(UNROLLED_NODES, **UNROLLED)

    def density(weight: torch.Tensor) -> torch.Tensor:
        return solver.solve(network_problem(supplier, population_weight=weight)).density

    mapped = torch.func.vmap(density)(weights)
    batched = solver.solve(
        network_problem(
            supplier, population_weight=weights[:, None].expand(-1, len(supplier))
        )
    ).density

    torch.testing.assert_close(
        mapped,
        batched,
        rtol=rounding_tolerance(torch.float64),
        atol=rounding_tolerance(torch.float64),
    )


@pytest.mark.parametrize("adaptive", [False, True])
def test_devices_and_dtypes(
    device: torch.device, dtype: torch.dtype, adaptive: bool
) -> None:
    supplier = NETWORKS["tree"]
    # Ten times above the residual that float32 reaches on this game.
    tol = 1e-3 if dtype == torch.float32 else 1e-9
    solver = GaussSeidelSolver(
        FixedPointSolver(tol=tol, max_iter=50),
        tol=tol,
        acceleration="aitken" if adaptive else None,
    )

    result = solver.solve(network_problem(supplier, dtype=dtype, device=device))
    reference = solution("tree")

    assert bool(result.status.converged)
    for name in ("value", "density", "order_rate"):
        field = getattr(result, name)
        assert field.dtype == dtype, name
        assert field.device.type == device.type, name
        error = (field.cpu().double() - getattr(reference, name)).abs().amax()
        assert float(error) < 100 * tol, name


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype")
def test_solve_has_no_synchronising_operator_on_a_gpu() -> None:
    problem = network_problem(NETWORKS["tree"], device="cuda")
    solver = GaussSeidelSolver(UNROLLED_NODES, **UNROLLED)
    solver.solve(problem)
    torch.cuda.synchronize()

    torch.cuda.set_sync_debug_mode("error")
    try:
        solver.solve(problem)
    finally:
        torch.cuda.set_sync_debug_mode("default")


# Gradients.


def test_gradients_of_an_unrolled_solve_are_correct() -> None:
    # A root that supplies one customer, on a grid with no point at zero.
    # Every tensor input of the problem is checked: the costs of the
    # Hamiltonian, the demand, the fill factor, the volatility, the
    # population weight, the coupling, the initial density and the terminal
    # cost. Two sweeps pass the stockouts of the root to its customer. The
    # node solver makes one iteration of one Newton step, since the
    # gradients of its unrolled iterations are checked in test_fixed_point.
    grid = Grid(lower=-2.3, upper=2.7, size=6)
    points = grid.points(dtype=torch.float64)
    density = torch.exp(-0.5 * (points - 0.4) ** 2)
    density = density / midpoint(density, spacing=grid.spacing)
    inputs = tuple(
        torch.tensor(value, dtype=torch.float64).requires_grad_()
        for value in (
            [1.0, 1.5],
            [0.5, 0.8],
            [2.0, 1.0],
            [[0.3], [0.6]],
            [[0.9], [0.8]],
            [0.6, 0.5],
            [1.0, 1.3],
            [1.5, 2.0],
            [0.5, -0.5],
            torch.stack([density, density.flip(-1)]).tolist(),
            (0.1 * (points - 0.3) ** 2).tolist(),
        )
    )

    def solve(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
        (
            ordering_cost,
            deviation_cost,
            target,
            demand,
            fill,
            volatility,
            weight,
            coupling_deviation,
            mean_weight,
            initial,
            terminal,
        ) = tensors
        problem = FiniteHorizonProblem(
            hamiltonian=LinearQuadraticHamiltonian(
                ordering_cost, deviation_cost, target
            ),
            grid=grid,
            time_grid=TimeGrid(horizon=0.5, steps=2),
            demand=demand,
            volatility=volatility,
            initial_density=initial,
            terminal_cost=terminal,
            coupling_cost=MeanTargetCouplingCost(coupling_deviation, mean_weight),
            fill_factor=fill,
            network=SupplyNetwork([None, 0]),
            population_weight=weight,
        )
        solver = GaussSeidelSolver(
            FixedPointSolver(max_iter=1, tol=1e-300, newton_iterations=1),
            max_iter=2,
            tol=1e-300,
        )
        result = solver.solve(problem)
        return result.value, result.density, result.order_rate

    assert gradcheck(solve, inputs)
    assert gradgradcheck(solve, inputs)


def test_gradient_of_a_parameter_is_bitwise_repeatable() -> None:
    def gradient() -> torch.Tensor:
        weight = nn.Parameter(coefficients(3)["population_weight"])
        problem = network_problem(NETWORKS["serial"], population_weight=weight)
        GaussSeidelSolver(UNROLLED_NODES, **UNROLLED).solve(
            problem
        ).value.sum().backward()
        assert weight.grad is not None
        return weight.grad

    first = gradient()

    assert bool((first[1:] != 0).all())
    assert torch.equal(gradient(), first)


# Starts from a guess of the density.


def low_inventory_guess(count: int, mean: float = 0.5) -> torch.Tensor:
    """Return normal densities around `mean`, shape `(count, Nt + 1, Nx)`.

    Their stockout probabilities are far above those of the equilibria of
    the tests, which start around 3 units.
    """
    points = GRID.points(dtype=torch.float64)
    density = gaussian_density(points, GRID.spacing, mean=mean, deviation=1.0)
    return density.expand(count, TIME_GRID.size, -1).clone()


def test_a_solve_from_its_own_density_converges_at_the_first_sweep() -> None:
    cold = solution("tree")
    problem = network_problem(NETWORKS["tree"], density_guess=cold.density)

    warm = SOLVER.solve(problem)

    assert int(cold.status.num_iterations) > 2
    assert int(warm.status.num_iterations) == 1
    assert bool(warm.status.converged)
    for name in ("value", "density", "order_rate"):
        torch.testing.assert_close(
            getattr(warm, name), getattr(cold, name), rtol=0.0, atol=1e-7, msg=name
        )


def test_the_first_sweep_reads_the_stockouts_of_the_guess() -> None:
    supplier = NETWORKS["tree"]
    guess = low_inventory_guess(len(supplier))
    problem = network_problem(supplier, density_guess=guess)

    first = GaussSeidelSolver(NODE_SOLVER, max_iter=1).solve(problem)

    # The nodes solved alone, with the fill factor that `fill_factor` gives
    # for the guess and the demand of the orders of the sweep, return it.
    demand, _ = couplings(problem, first.density, first.order_rate)
    _, fill = couplings(problem, guess, first.order_rate)
    alone = NODE_SOLVER.solve(independent_problem(problem, demand, fill))
    free = solution("tree", rationing=False)
    root = supplier.index(None)
    others = [node for node in range(len(supplier)) if node != root]
    assert bool((fill[others] < 0.9).all())
    assert float((first.density - free.density).abs().amax()) > 1e-3
    for name in ("value", "density", "order_rate"):
        torch.testing.assert_close(
            getattr(first, name), getattr(alone, name), rtol=0.0, atol=1e-7, msg=name
        )


def test_the_first_time_point_of_the_guess_is_not_read_by_the_sweeps() -> None:
    supplier = NETWORKS["serial"]
    guess = low_inventory_guess(len(supplier))
    other = guess.clone()
    other[..., 0, :] = math.nan
    solver = GaussSeidelSolver(UNROLLED_NODES, **UNROLLED)

    first = solver.solve(network_problem(supplier, density_guess=guess))
    second = solver.solve(network_problem(supplier, density_guess=other))

    for name in ("value", "density", "order_rate"):
        assert torch.equal(getattr(first, name), getattr(second, name)), name


def test_a_guess_far_from_the_equilibrium_leads_to_the_same_equilibrium() -> None:
    supplier = NETWORKS["tree"]
    cold = solution("tree")
    guess = low_inventory_guess(len(supplier))

    warm = SOLVER.solve(network_problem(supplier, density_guess=guess))

    assert bool(warm.status.converged)
    for name in ("value", "density", "order_rate"):
        torch.testing.assert_close(
            getattr(warm, name), getattr(cold, name), rtol=0.0, atol=1e-7, msg=name
        )


def test_a_guess_from_a_nearby_network_saves_sweeps() -> None:
    supplier = NETWORKS["tree"]
    cold = solution("tree")
    nearby = SOLVER.solve(network_problem(supplier, fill_factor=0.98))

    warm = SOLVER.solve(network_problem(supplier, density_guess=nearby.density))

    assert bool(warm.status.converged)
    assert int(warm.status.num_iterations) < int(cold.status.num_iterations)
    for name in ("value", "density", "order_rate"):
        torch.testing.assert_close(
            getattr(warm, name), getattr(cold, name), rtol=0.0, atol=1e-7, msg=name
        )


def test_without_rationing_the_stockouts_of_the_guess_are_not_read() -> None:
    supplier = NETWORKS["tree"]
    guess = low_inventory_guess(len(supplier))
    problem = network_problem(supplier, rationing=False, density_guess=guess)

    warm = SOLVER.solve(problem)
    free = solution("tree", rationing=False)

    assert int(warm.status.num_iterations) == 1
    assert bool(warm.status.converged)
    for name in ("value", "density", "order_rate"):
        torch.testing.assert_close(
            getattr(warm, name), getattr(free, name), rtol=0.0, atol=1e-8, msg=name
        )


def test_batched_guesses_equal_looped_solves() -> None:
    supplier = NETWORKS["tree"]
    means = (0.0, 1.0, 2.0)
    guess = torch.stack([low_inventory_guess(len(supplier), mean) for mean in means])
    solver = GaussSeidelSolver(NODE_SOLVER, max_iter=3, tol=1e-9)

    batched = solver.solve(network_problem(supplier, density_guess=guess))

    for index in range(len(means)):
        alone = solver.solve(network_problem(supplier, density_guess=guess[index]))
        for name in ("value", "density", "order_rate"):
            torch.testing.assert_close(
                getattr(batched, name)[index],
                getattr(alone, name),
                rtol=rounding_tolerance(torch.float64),
                atol=rounding_tolerance(torch.float64),
                msg=f"{name} of scenario {index}",
            )
    assert batched.density.shape[0] == len(means)
    assert float((batched.density[0] - batched.density[2]).abs().amax()) > 1e-6


def test_vmap_over_the_guess_equals_the_batched_solve() -> None:
    supplier = NETWORKS["serial"]
    guess = torch.stack(
        [low_inventory_guess(len(supplier), mean) for mean in (0.0, 2.0)]
    )
    solver = GaussSeidelSolver(UNROLLED_NODES, **UNROLLED)

    def density(trajectory: torch.Tensor) -> torch.Tensor:
        return solver.solve(network_problem(supplier, density_guess=trajectory)).density

    mapped = torch.func.vmap(density)(guess)
    batched = solver.solve(network_problem(supplier, density_guess=guess)).density

    torch.testing.assert_close(
        mapped,
        batched,
        rtol=rounding_tolerance(torch.float64),
        atol=rounding_tolerance(torch.float64),
    )
    assert float((batched[0] - batched[1]).abs().amax()) > 1e-6


def test_a_solve_from_a_guess_preserves_device_and_dtype(
    device: torch.device, dtype: torch.dtype
) -> None:
    supplier = NETWORKS["tree"]
    tol = 1e-3 if dtype == torch.float32 else 1e-9
    solver = GaussSeidelSolver(FixedPointSolver(tol=tol, max_iter=50), tol=tol)
    guess = solution("tree").density.to(device=device, dtype=dtype)

    result = solver.solve(
        network_problem(supplier, dtype=dtype, device=device, density_guess=guess)
    )
    reference = solution("tree")

    assert bool(result.status.converged)
    for name in ("value", "density", "order_rate"):
        field = getattr(result, name)
        assert field.dtype == dtype, name
        assert field.device.type == device.type, name
        error = (field.cpu().double() - getattr(reference, name)).abs().amax()
        assert float(error) < 100 * tol, name


def test_gradients_with_respect_to_the_guess_are_correct() -> None:
    # A root that supplies one customer, over one time step. The guess
    # reaches the result through the stockouts of the first sweep and
    # through the first iterate of every node solve.
    grid = Grid(lower=-2.3, upper=2.7, size=6)
    points = grid.points(dtype=torch.float64)
    density = torch.exp(-0.5 * (points - 0.4) ** 2)
    density = density / midpoint(density, spacing=grid.spacing)
    initial = torch.stack([density, density.flip(-1)])
    inputs = (
        initial.flip(0).unsqueeze(-2).expand(2, 2, 6).clone().requires_grad_(),
        torch.tensor([[0.9], [0.8]], dtype=torch.float64, requires_grad=True),
    )

    def solve(guess: torch.Tensor, fill: torch.Tensor) -> tuple[torch.Tensor, ...]:
        problem = FiniteHorizonProblem(
            hamiltonian=LinearQuadraticHamiltonian(
                torch.tensor([1.0, 1.5], dtype=torch.float64),
                torch.tensor([0.5, 0.8], dtype=torch.float64),
                torch.tensor([2.0, 1.0], dtype=torch.float64),
            ),
            grid=grid,
            time_grid=TimeGrid(horizon=0.25, steps=1),
            demand=torch.tensor([[0.3], [0.6]], dtype=torch.float64),
            volatility=torch.tensor([0.6, 0.5], dtype=torch.float64),
            initial_density=initial,
            coupling_cost=MeanTargetCouplingCost(1.5, 0.5, dtype=torch.float64),
            fill_factor=fill,
            network=SupplyNetwork([None, 0]),
            density_guess=guess,
        )
        solver = GaussSeidelSolver(
            FixedPointSolver(max_iter=1, tol=1e-300, newton_iterations=1),
            max_iter=1,
            tol=1e-300,
        )
        result = solver.solve(problem)
        return result.value, result.density, result.order_rate

    assert gradcheck(solve, inputs)
    assert gradgradcheck(solve, inputs)
    value, *_ = solve(*inputs)
    (gradient,) = torch.autograd.grad(value.sum(), inputs[0])
    # The stockouts of the root ration its customer, node 1, and the guess
    # of a node at the first time point is replaced by its initial density.
    assert bool((gradient[..., 0, :] == 0).all())
    assert float(gradient[0, 1:].abs().amax()) > 1e-6
    assert float(gradient[1, 1:].abs().amax()) > 1e-6


# Budgets.


def test_host_syncs_are_one_per_sweep_on_top_of_the_node_solves(
    host_sync_counter: HostSyncCounter,
) -> None:
    supplier = NETWORKS["tree"]
    levels = max(node_levels(supplier)) + 1
    problem = network_problem(supplier, coupled=False)
    node = network_problem([None], coupled=False)

    with host_sync_counter() as node_syncs:
        GaussSeidelSolver(NODE_SOLVER).solve(node)
    with host_sync_counter() as every:
        result = SOLVER.solve(problem)
    with host_sync_counter() as never:
        GaussSeidelSolver(UNROLLED_NODES, **UNROLLED).solve(problem)

    # Without a coupling cost every node solve converges at its first
    # checkpoint, one read, and each sweep adds one read of its own.
    sweeps = int(result.status.num_iterations)
    assert node_syncs == ["__bool__"] * 2
    assert every == ["__bool__"] * (sweeps * (levels + 1))
    assert never == []


def test_a_guess_adds_no_host_sync(host_sync_counter: HostSyncCounter) -> None:
    supplier = NETWORKS["tree"]
    guess = low_inventory_guess(len(supplier))
    syncs = []
    for density_guess in (None, guess):
        problem = network_problem(supplier, density_guess=density_guess)
        with host_sync_counter() as every:
            GaussSeidelSolver(NODE_SOLVER, max_iter=2, tol=1e-300).solve(problem)
        with host_sync_counter() as never:
            GaussSeidelSolver(UNROLLED_NODES, **UNROLLED).solve(problem)
        assert never == []
        syncs.append(every)

    assert syncs[1] == syncs[0]


def test_a_guess_adds_one_operation_per_level_to_a_sweep(
    operation_counter: OperationCounter,
) -> None:
    supplier = NETWORKS["serial"]
    guess = low_inventory_guess(len(supplier))
    problem = network_problem(supplier, coupled=False, density_guess=guess)
    node = network_problem([None], coupled=False)
    counts = []
    for max_iter in (1, 2):
        with operation_counter() as operations:
            GaussSeidelSolver(
                UNROLLED_NODES, max_iter=max_iter, tol=1e-300, check_interval=5
            ).solve(problem)
        counts.append(len(operations))
    alone = with_density_guess(
        independent_problem(node, node.demand, node.fill_factor), guess[:1]
    )
    with operation_counter() as node_operations:
        UNROLLED_NODES.solve(alone)

    # The selection of the guess of the nodes of each level, three levels.
    sweep = counts[1] - counts[0] - 3 * len(node_operations)
    assert sweep == OPERATIONS_PER_SWEEP + 3


def test_operation_count_per_sweep_is_fixed(
    operation_counter: OperationCounter,
) -> None:
    problem = network_problem(NETWORKS["serial"], coupled=False)
    node = network_problem([None], coupled=False)
    counts = []
    for max_iter in (1, 2):
        with operation_counter() as operations:
            GaussSeidelSolver(
                UNROLLED_NODES, max_iter=max_iter, tol=1e-300, check_interval=5
            ).solve(problem)
        counts.append(len(operations))
    with operation_counter() as node_operations:
        UNROLLED_NODES.solve(independent_problem(node, node.demand, node.fill_factor))

    # A sweep of the serial chain is three node solves, the demand and the
    # fill factor of each level, the writes of its results, the residual and
    # the freezing. Shapes fix the count.
    assert counts[1] - counts[0] - 3 * len(node_operations) == OPERATIONS_PER_SWEEP


# The ergodic network.

ERGODIC_GRID = Grid(lower=-6.0, upper=9.0, size=61)
ERGODIC_NODE_SOLVER = ErgodicSolver(tol=1e-11)
ERGODIC_SOLVER = GaussSeidelSolver(ERGODIC_NODE_SOLVER, tol=1e-10)
ERGODIC_FIELDS = ("value", "density", "order_rate", "ergodic_constant")

# A solve with a fixed number of sweeps and node iterations: no flag is read.
UNROLLED_ERGODIC_NODES = ErgodicSolver(max_iter=2, tol=1e-300, check_interval=5)

# Operations of one sweep of a serial chain of 3 ergodic nodes on top of its
# three node solves (see `test_operation_count_per_ergodic_sweep_is_fixed`).
OPERATIONS_PER_ERGODIC_SWEEP = 138


def ergodic_coefficients(count: int) -> dict[str, torch.Tensor]:
    """Return coefficients that differ from node to node, shape `(count,)`.

    Every node has a demand of its own, and the backlog at the lower end of
    `ERGODIC_GRID` costs more than ordering at the demand of any node of
    `NETWORKS`, so no density settles at that end.
    """
    nodes = torch.arange(count, dtype=torch.float64)
    return {
        "holding_cost": 0.1 + 0.05 * nodes,
        "backlog_cost": 2.0 + 0.5 * nodes,
        "demand": 0.1 + 0.05 * nodes,
        "volatility": 0.6 + 0.1 * nodes,
        "population_weight": 1.0 + 0.25 * nodes,
    }


def ergodic_problem(
    supplier: list[int | None],
    *,
    coupled: bool = False,
    grid: Grid = ERGODIC_GRID,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    **changes: Any,
) -> ErgodicProblem:
    """Return an ergodic game on the network of `supplier`, with `changes`."""
    options: dict[str, Any] = {"dtype": dtype, "device": device}
    values = {
        name: tensor.to(**options)
        for name, tensor in ergodic_coefficients(len(supplier)).items()
    }
    arguments: dict[str, Any] = {
        "hamiltonian": OrderRateHamiltonian(
            1.0, values["holding_cost"], values["backlog_cost"], **options
        ),
        "grid": grid,
        "demand": values["demand"],
        "volatility": values["volatility"],
        "coupling_cost": LocalCouplingCost(0.5, **options) if coupled else None,
        "network": SupplyNetwork(supplier, device=device),
        "population_weight": values["population_weight"],
    }
    arguments.update(changes)
    return ErgodicProblem(**arguments)


def independent_ergodic_problem(
    problem: ErgodicProblem, demand: torch.Tensor, fill: torch.Tensor
) -> ErgodicProblem:
    """Return the nodes of `problem` without the network, with the given couplings."""
    return ErgodicProblem(
        hamiltonian=problem.hamiltonian,
        grid=problem.grid,
        demand=demand,
        volatility=problem.volatility,
        coupling_cost=problem.coupling_cost,
        fill_factor=fill,
    )


@functools.cache
def ergodic_solution(network: str, *, rationing: bool = True) -> ErgodicResult:
    """Return the solve of `ERGODIC_SOLVER` on a named network, shared by tests."""
    return ERGODIC_SOLVER.solve(ergodic_problem(NETWORKS[network], rationing=rationing))


def ergodic_couplings(
    problem: ErgodicProblem, result: ErgodicResult
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the demand and the fill factor of a solution, by the public functions."""
    network = problem.network
    assert network is not None
    flow = order_flow(
        result.order_rate,
        result.density,
        network=network,
        grid=problem.grid,
        population_weight=problem.population_weight,
    )
    supplied = fill_factor(result.density, network=network, grid=problem.grid)
    if not problem.rationing:
        supplied = torch.ones_like(supplied)
    return problem.demand + flow, problem.fill_factor * supplied


@pytest.mark.parametrize("supplier", NETWORKS.values(), ids=NETWORK_IDS)
def test_without_rationing_one_sweep_solves_the_ergodic_network_from_the_leaves_up(
    supplier: list[int | None],
) -> None:
    problem = ergodic_problem(supplier, coupled=True, rationing=False, fill_factor=0.9)
    values = ergodic_coefficients(len(supplier))

    def solve_node(node: int, orders: torch.Tensor) -> tuple[torch.Tensor, ...]:
        alone = ErgodicProblem(
            hamiltonian=OrderRateHamiltonian(
                1.0,
                values["holding_cost"][node : node + 1],
                values["backlog_cost"][node : node + 1],
                dtype=torch.float64,
            ),
            grid=ERGODIC_GRID,
            demand=values["demand"][node : node + 1] + orders,
            volatility=values["volatility"][node : node + 1],
            coupling_cost=LocalCouplingCost(0.5, dtype=torch.float64),
            fill_factor=0.9,
        )
        result = ERGODIC_NODE_SOLVER.solve(alone)
        # A stationary solution is a trajectory of one time point.
        return result.value, result.density, result.order_rate

    result = ERGODIC_SOLVER.solve(problem)
    expected = sequential_network_solution(
        supplier,
        solve_node,
        population_weight=values["population_weight"].tolist(),
        spacing=ERGODIC_GRID.spacing,
    )

    assert bool(result.status.converged)
    assert int(result.status.num_iterations) == 1
    assert float(result.status.residual) == 0.0
    for node, fields in enumerate(expected):
        for name, field in zip(("value", "density", "order_rate"), fields, strict=True):
            torch.testing.assert_close(
                getattr(result, name)[node : node + 1],
                field,
                rtol=0.0,
                atol=1e-8,
                msg=f"{name} of node {node}",
            )


@pytest.mark.parametrize(
    ("supplier", "coupled"),
    [(supplier, False) for supplier in NETWORKS.values()]
    + [(NETWORKS["serial"], True)],
    ids=[*NETWORK_IDS, "serial-coupled"],
)
def test_the_ergodic_solution_with_rationing_is_a_fixed_point_of_the_couplings(
    supplier: list[int | None], coupled: bool
) -> None:
    problem = ergodic_problem(supplier, coupled=coupled, fill_factor=0.95)
    root = supplier.index(None)
    others = [node for node in range(len(supplier)) if node != root]

    result = ERGODIC_SOLVER.solve(problem)
    demand, fill = ergodic_couplings(problem, result)
    alone = ERGODIC_NODE_SOLVER.solve(
        independent_ergodic_problem(problem, demand, fill)
    )

    assert bool(result.status.converged)
    assert int(result.status.num_iterations) > 1
    assert float(result.status.residual) < 1e-10
    assert bool((fill[others] < 0.95).all())
    torch.testing.assert_close(fill[root], torch.full_like(fill[root], 0.95))
    for name in ERGODIC_FIELDS:
        torch.testing.assert_close(
            getattr(alone, name), getattr(result, name), rtol=0.0, atol=1e-7, msg=name
        )


def stationary_coupling_errors(size: int, *, rationing: bool) -> dict[str, float]:
    """Return the largest errors of the couplings of the tree to the closed form."""
    supplier = NETWORKS["tree"]
    grid = Grid(lower=-6.0, upper=9.0, size=size)
    problem = ergodic_problem(
        supplier, grid=grid, fill_factor=0.95, rationing=rationing
    )
    values = {
        name: tensor.tolist()
        for name, tensor in ergodic_coefficients(len(supplier)).items()
    }
    stockout, fill, demand = (
        torch.tensor(expected, dtype=torch.float64)
        for expected in stationary_network_couplings(
            supplier,
            holding_cost=values["holding_cost"],
            backlog_cost=values["backlog_cost"],
            demand=values["demand"],
            fill_factor=[0.95] * len(supplier),
            population_weight=values["population_weight"],
            rationing=rationing,
        )
    )

    result = ERGODIC_SOLVER.solve(problem)
    found_demand, found_fill = ergodic_couplings(problem, result)
    found_stockout = lower_partial_moment(result.density, 0.0, grid=grid)

    assert bool(result.status.converged)
    return {
        "stockout": float((found_stockout - stockout).abs().max()),
        "fill_factor": float((found_fill - fill).abs().max()),
        "demand": float((found_demand - demand).abs().max()),
    }


@pytest.mark.parametrize("rationing", [False, True], ids=["free", "rationed"])
def test_the_stationary_couplings_converge_to_their_closed_form(
    rationing: bool,
) -> None:
    # The stockouts sit at the newsvendor ratio and the filled orders of
    # every node balance its demand. The orders at the central difference
    # leave an error of first order in the grid spacing in the demand
    # (`test_stationary_orders_balance_the_demand_at_first_order` of
    # tests/coupling/test_demand.py), which adds up along the network. The
    # stockouts keep an error near 1.3e-3 on both grids, that of the
    # reflecting lower end at the demand of the root.
    coarse = stationary_coupling_errors(61, rationing=rationing)
    fine = stationary_coupling_errors(121, rationing=rationing)

    for errors in (coarse, fine):
        assert errors["stockout"] < 2e-3
        assert errors["fill_factor"] < 2e-3
    assert 1.8 < coarse["demand"] / fine["demand"] < 2.2


@pytest.mark.parametrize("network", NETWORK_IDS)
def test_every_stationary_density_keeps_its_mass_and_sign(network: str) -> None:
    result = ergodic_solution(network)
    spacing = ERGODIC_GRID.spacing
    tolerance = rounding_tolerance(torch.float64)

    mass = midpoint(result.density, spacing=spacing)
    torch.testing.assert_close(mass, torch.ones_like(mass), rtol=0.0, atol=tolerance)
    assert bool((result.density >= 0).all())
    assert bool((result.order_rate >= 0).all())
    # The value is relative, and its sum rounds with its largest entries.
    scale = spacing * result.value.abs().sum(dim=-1)
    assert bool(((spacing * result.value.sum(dim=-1)).abs() <= tolerance * scale).all())


def test_stationary_rationing_raises_the_long_run_cost_of_the_customers() -> None:
    # A smaller fill factor gives a smaller Hamiltonian, so a customer pays
    # more per unit of time. The root pays more as well, since its customers
    # order more to receive the same.
    supplier = NETWORKS["tree"]

    rationed = ergodic_solution("tree")
    free = ergodic_solution("tree", rationing=False)

    gap = rationed.ergodic_constant - free.ergodic_constant
    assert len(supplier) == gap.numel()
    assert bool((gap > 1e-4).all())


def test_the_first_ergodic_sweep_is_the_solve_without_rationing() -> None:
    supplier = NETWORKS["tree"]

    first = GaussSeidelSolver(ERGODIC_NODE_SOLVER, max_iter=1).solve(
        ergodic_problem(supplier)
    )
    free = ergodic_solution("tree", rationing=False)

    assert not bool(first.status.converged)
    assert float(first.status.residual) > 1e-3
    for name in ERGODIC_FIELDS:
        assert torch.equal(getattr(first, name), getattr(free, name)), name


def test_an_ergodic_network_of_one_node_equals_its_node_solve() -> None:
    problem = ergodic_problem([None])
    alone = ERGODIC_NODE_SOLVER.solve(
        independent_ergodic_problem(problem, problem.demand, problem.fill_factor)
    )

    result = ERGODIC_SOLVER.solve(problem)

    assert int(result.status.num_iterations) == 1
    for name in ERGODIC_FIELDS:
        assert torch.equal(getattr(result, name), getattr(alone, name)), name


# The implicit Euler step has the stationary points of the ergodic system for
# every time step, and both networks read the couplings in the same way, so
# the finite-horizon network that starts at the stationary densities and ends
# at the stationary values stays there, with values that grow by the ergodic
# constant per unit of time.
def test_the_ergodic_network_is_stationary_in_the_finite_horizon_network() -> None:
    supplier = NETWORKS["tree"]
    stationary = ergodic_solution("tree")
    values = ergodic_coefficients(len(supplier))
    time_grid = TimeGrid(horizon=1.5, steps=3)
    problem = FiniteHorizonProblem(
        hamiltonian=OrderRateHamiltonian(
            1.0, values["holding_cost"], values["backlog_cost"], dtype=torch.float64
        ),
        grid=ERGODIC_GRID,
        time_grid=time_grid,
        demand=values["demand"].unsqueeze(-1),
        volatility=values["volatility"],
        initial_density=stationary.density,
        terminal_cost=stationary.value,
        network=SupplyNetwork(supplier),
        population_weight=values["population_weight"],
    )
    times = time_grid.times(dtype=torch.float64)
    growth = stationary.ergodic_constant[:, None, None] * (1.5 - times)[:, None]

    result = SOLVER.solve(problem)

    assert bool(result.status.converged)
    torch.testing.assert_close(
        result.value, stationary.value.unsqueeze(-2) + growth, rtol=0.0, atol=1e-7
    )
    for name in ("density", "order_rate"):
        torch.testing.assert_close(
            getattr(result, name),
            getattr(stationary, name).unsqueeze(-2).expand_as(result.density),
            rtol=0.0,
            atol=1e-7,
            msg=name,
        )


def test_an_ergodic_node_solver_that_does_not_converge_is_reported() -> None:
    # One iteration of each stage does not solve a node.
    solver = GaussSeidelSolver(ErgodicSolver(max_iter=1), max_iter=3)

    status = solver.solve(ergodic_problem(NETWORKS["serial"], coupled=True)).status

    assert not bool(status.converged)
    assert math.isinf(float(status.residual))
    assert int(status.num_iterations) == 3


def test_ergodic_check_interval_does_not_change_the_result() -> None:
    every = ergodic_solution("tree")
    rarely = GaussSeidelSolver(ERGODIC_NODE_SOLVER, tol=1e-10, check_interval=3).solve(
        ergodic_problem(NETWORKS["tree"])
    )

    assert torch.equal(rarely.status.num_iterations, every.status.num_iterations)
    for name in ERGODIC_FIELDS:
        assert torch.equal(getattr(rarely, name), getattr(every, name)), name


@pytest.mark.parametrize("adaptive", [False, True])
def test_batched_ergodic_scenarios_equal_looped_solves(adaptive: bool) -> None:
    solver = (
        GaussSeidelSolver(ERGODIC_NODE_SOLVER, tol=1e-10, acceleration="aitken")
        if adaptive
        else ERGODIC_SOLVER
    )
    # No order of the first scenario is filled, whatever the stockouts, so
    # it converges after one sweep and is frozen while the others run.
    supplier = NETWORKS["tree"]
    fills = torch.tensor([0.0, 0.95, 0.8], dtype=torch.float64)

    def problem(fill: torch.Tensor) -> ErgodicProblem:
        return ergodic_problem(supplier, fill_factor=fill)

    batched = solver.solve(problem(fills[:, None].expand(-1, len(supplier))))

    assert batched.value.shape == (3, len(supplier), ERGODIC_GRID.size)
    assert batched.ergodic_constant.shape == (3, len(supplier))
    assert bool(batched.status.converged.all())
    counts = batched.status.num_iterations.tolist()
    assert counts[0] == 1 < counts[1]
    for index, fill in enumerate(fills):
        alone = solver.solve(problem(fill.expand(len(supplier))))
        assert int(alone.status.num_iterations) == counts[index]
        for name in ERGODIC_FIELDS:
            torch.testing.assert_close(
                getattr(batched, name)[index],
                getattr(alone, name),
                rtol=rounding_tolerance(torch.float64),
                atol=rounding_tolerance(torch.float64),
                msg=f"{name} of scenario {index}",
            )


def test_vmap_of_an_ergodic_network_equals_the_batched_solve() -> None:
    supplier = NETWORKS["serial"]
    weights = torch.tensor([0.5, 1.5], dtype=torch.float64)
    solver = GaussSeidelSolver(UNROLLED_ERGODIC_NODES, **UNROLLED)

    def solve(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        result = solver.solve(ergodic_problem(supplier, population_weight=weight))
        return result.density, result.ergodic_constant

    density, constant = torch.func.vmap(solve)(weights)
    batched = solver.solve(
        ergodic_problem(
            supplier, population_weight=weights[:, None].expand(-1, len(supplier))
        )
    )

    tolerance = rounding_tolerance(torch.float64)
    torch.testing.assert_close(density, batched.density, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(
        constant, batched.ergodic_constant, rtol=tolerance, atol=tolerance
    )


def test_ergodic_devices_and_dtypes(device: torch.device, dtype: torch.dtype) -> None:
    supplier = NETWORKS["tree"]
    # Ten times above the residual that float32 reaches on this game.
    tol = 1e-3 if dtype == torch.float32 else 1e-10
    solver = GaussSeidelSolver(ErgodicSolver(tol=tol), tol=tol)

    result = solver.solve(ergodic_problem(supplier, dtype=dtype, device=device))
    reference = ergodic_solution("tree")

    assert bool(result.status.converged)
    for name in ERGODIC_FIELDS:
        field = getattr(result, name)
        assert field.dtype == dtype, name
        assert field.device.type == device.type, name
        assert field.shape == getattr(reference, name).shape, name
        error = (field.cpu().double() - getattr(reference, name)).abs().amax()
        assert float(error) < 100 * tol, name


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype")
def test_ergodic_solve_has_no_synchronising_operator_on_a_gpu() -> None:
    problem = ergodic_problem(NETWORKS["tree"], device="cuda")
    solver = GaussSeidelSolver(UNROLLED_ERGODIC_NODES, **UNROLLED)
    solver.solve(problem)
    torch.cuda.synchronize()

    torch.cuda.set_sync_debug_mode("error")
    try:
        solver.solve(problem)
    finally:
        torch.cuda.set_sync_debug_mode("default")


@pytest.mark.slow
def test_gradients_of_an_unrolled_ergodic_solve_are_correct() -> None:
    # A root that supplies one customer, on a grid with no point at zero.
    # Every tensor input of the problem is checked: the costs of the
    # Hamiltonian, the demand, the fill factor, the volatility, the
    # population weight and the coupling. Two sweeps pass the stockouts of
    # the root to its customer.
    grid = Grid(lower=-2.3, upper=2.7, size=6)
    inputs = tuple(
        torch.tensor(value, dtype=torch.float64).requires_grad_()
        for value in (
            [1.0, 1.5],
            [0.5, 0.8],
            [2.0, 1.0],
            [0.3, 0.6],
            [0.9, 0.8],
            [0.6, 0.5],
            [1.0, 1.3],
            [1.5, 2.0],
            [0.5, -0.5],
        )
    )

    def solve(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
        (
            ordering_cost,
            deviation_cost,
            target,
            demand,
            fill,
            volatility,
            weight,
            coupling_deviation,
            mean_weight,
        ) = tensors
        problem = ErgodicProblem(
            hamiltonian=LinearQuadraticHamiltonian(
                ordering_cost, deviation_cost, target
            ),
            grid=grid,
            demand=demand,
            volatility=volatility,
            coupling_cost=MeanTargetCouplingCost(coupling_deviation, mean_weight),
            fill_factor=fill,
            network=SupplyNetwork([None, 0]),
            population_weight=weight,
        )
        solver = GaussSeidelSolver(
            ErgodicSolver(max_iter=1, tol=1e-300, check_interval=5),
            max_iter=2,
            tol=1e-300,
        )
        result = solver.solve(problem)
        return tuple(getattr(result, name) for name in ERGODIC_FIELDS)

    assert gradcheck(solve, inputs)
    assert gradgradcheck(solve, inputs)


def test_gradient_of_a_converged_ergodic_network_matches_finite_differences() -> None:
    # The long-run cost of the root with respect to the backlog cost of the
    # leaf, which reaches it through the orders and the stockouts.
    supplier = NETWORKS["serial"]
    values = ergodic_coefficients(len(supplier))
    solver = GaussSeidelSolver(ErgodicSolver(tol=1e-12), tol=1e-12)

    def root_cost(backlog_cost: torch.Tensor) -> torch.Tensor:
        problem = ergodic_problem(
            supplier,
            hamiltonian=OrderRateHamiltonian(
                1.0, values["holding_cost"], backlog_cost, dtype=torch.float64
            ),
        )
        constant: torch.Tensor = solver.solve(problem).ergodic_constant[0]
        return constant

    backlog = nn.Parameter(values["backlog_cost"].clone())
    root_cost(backlog).backward()
    step = torch.tensor([0.0, 0.0, 1e-5], dtype=torch.float64)
    difference = (
        root_cost(values["backlog_cost"] + step)
        - root_cost(values["backlog_cost"] - step)
    ) / 2e-5

    assert backlog.grad is not None
    assert abs(float(difference)) > 1e-4
    torch.testing.assert_close(backlog.grad[2], difference, rtol=1e-5, atol=0.0)


def test_gradient_of_an_ergodic_parameter_is_bitwise_repeatable() -> None:
    def gradient() -> torch.Tensor:
        weight = nn.Parameter(ergodic_coefficients(3)["population_weight"])
        problem = ergodic_problem(NETWORKS["serial"], population_weight=weight)
        GaussSeidelSolver(UNROLLED_ERGODIC_NODES, **UNROLLED).solve(
            problem
        ).value.sum().backward()
        assert weight.grad is not None
        return weight.grad

    first = gradient()

    assert bool((first[1:] != 0).all())
    assert torch.equal(gradient(), first)


def test_ergodic_host_syncs_are_one_per_sweep_on_top_of_the_node_solves(
    host_sync_counter: HostSyncCounter,
) -> None:
    problem = ergodic_problem(NETWORKS["tree"])

    with host_sync_counter() as every:
        GaussSeidelSolver(UNROLLED_ERGODIC_NODES, max_iter=3, tol=1e-300).solve(problem)
    with host_sync_counter() as never:
        GaussSeidelSolver(UNROLLED_ERGODIC_NODES, **UNROLLED).solve(problem)

    assert every == ["__bool__"] * 3
    assert never == []


def test_operation_count_per_ergodic_sweep_is_fixed(
    operation_counter: OperationCounter,
) -> None:
    problem = ergodic_problem(NETWORKS["serial"])
    node = ergodic_problem([None])
    counts = []
    for max_iter in (1, 2):
        with operation_counter() as operations:
            GaussSeidelSolver(
                UNROLLED_ERGODIC_NODES, max_iter=max_iter, tol=1e-300, check_interval=5
            ).solve(problem)
        counts.append(len(operations))
    with operation_counter() as operations:
        UNROLLED_ERGODIC_NODES.solve(
            independent_ergodic_problem(node, node.demand, node.fill_factor)
        )
    node_operations = len(operations)

    # A sweep of the serial chain is three node solves, the demand and the
    # fill factor of each level, the writes of its results, the residual and
    # the freezing. Shapes fix the count.
    assert counts[1] - counts[0] - 3 * node_operations == OPERATIONS_PER_ERGODIC_SWEEP


# The ergodic network from a guess of the density.


def low_stationary_guess(count: int, mean: float = 0.5) -> torch.Tensor:
    """Return normal densities around `mean` on `ERGODIC_GRID`, shape `(count, Nx)`."""
    points = ERGODIC_GRID.points(dtype=torch.float64)
    density = gaussian_density(points, ERGODIC_GRID.spacing, mean=mean, deviation=1.0)
    return density.expand(count, -1).clone()


def test_an_ergodic_solve_from_its_own_density_converges_at_the_first_sweep() -> None:
    cold = ergodic_solution("tree")
    problem = ergodic_problem(NETWORKS["tree"], density_guess=cold.density)

    warm = ERGODIC_SOLVER.solve(problem)

    assert int(cold.status.num_iterations) > 2
    assert int(warm.status.num_iterations) == 1
    assert bool(warm.status.converged)
    for name in ERGODIC_FIELDS:
        torch.testing.assert_close(
            getattr(warm, name), getattr(cold, name), rtol=0.0, atol=1e-7, msg=name
        )


def test_the_first_ergodic_sweep_reads_the_stockouts_of_the_guess() -> None:
    supplier = NETWORKS["tree"]
    guess = low_stationary_guess(len(supplier))
    problem = ergodic_problem(supplier, density_guess=guess)
    network = problem.network
    assert network is not None

    first = GaussSeidelSolver(ERGODIC_NODE_SOLVER, max_iter=1).solve(problem)

    demand, _ = ergodic_couplings(problem, first)
    fill = problem.fill_factor * fill_factor(guess, network=network, grid=problem.grid)
    alone = ERGODIC_NODE_SOLVER.solve(
        independent_ergodic_problem(problem, demand, fill)
    )
    free = ergodic_solution("tree", rationing=False)
    root = supplier.index(None)
    others = [node for node in range(len(supplier)) if node != root]
    assert bool((fill[others] < 0.9).all())
    assert float((first.density - free.density).abs().amax()) > 1e-3
    for name in ERGODIC_FIELDS:
        torch.testing.assert_close(
            getattr(first, name), getattr(alone, name), rtol=0.0, atol=1e-7, msg=name
        )


def test_an_ergodic_guess_far_from_the_equilibrium_leads_to_the_same_equilibrium() -> (
    None
):
    supplier = NETWORKS["tree"]
    cold = ergodic_solution("tree")
    guess = low_stationary_guess(len(supplier))

    warm = ERGODIC_SOLVER.solve(ergodic_problem(supplier, density_guess=guess))

    assert bool(warm.status.converged)
    for name in ERGODIC_FIELDS:
        torch.testing.assert_close(
            getattr(warm, name), getattr(cold, name), rtol=0.0, atol=1e-7, msg=name
        )


def test_an_ergodic_guess_shared_by_every_node_broadcasts() -> None:
    supplier = NETWORKS["tree"]
    guess = low_stationary_guess(len(supplier))
    solver = GaussSeidelSolver(UNROLLED_ERGODIC_NODES, **UNROLLED)

    shared = solver.solve(ergodic_problem(supplier, density_guess=guess[0]))
    repeated = solver.solve(ergodic_problem(supplier, density_guess=guess))

    for name in ERGODIC_FIELDS:
        assert torch.equal(getattr(shared, name), getattr(repeated, name)), name


def test_batched_ergodic_guesses_equal_looped_solves() -> None:
    supplier = NETWORKS["tree"]
    means = (0.0, 1.0, 2.0)
    guess = torch.stack([low_stationary_guess(len(supplier), mean) for mean in means])
    solver = GaussSeidelSolver(ERGODIC_NODE_SOLVER, max_iter=2, tol=1e-10)

    batched = solver.solve(ergodic_problem(supplier, density_guess=guess))

    for index in range(len(means)):
        alone = solver.solve(ergodic_problem(supplier, density_guess=guess[index]))
        for name in ERGODIC_FIELDS:
            torch.testing.assert_close(
                getattr(batched, name)[index],
                getattr(alone, name),
                rtol=0.0,
                atol=1e-9,
                msg=f"{name} of scenario {index}",
            )
    assert float((batched.density[0] - batched.density[2]).abs().amax()) > 1e-6


def test_vmap_over_an_ergodic_guess_equals_the_batched_solve() -> None:
    supplier = NETWORKS["serial"]
    guess = torch.stack(
        [low_stationary_guess(len(supplier), mean) for mean in (0.0, 2.0)]
    )
    solver = GaussSeidelSolver(UNROLLED_ERGODIC_NODES, **UNROLLED)

    def density(stationary: torch.Tensor) -> torch.Tensor:
        return solver.solve(ergodic_problem(supplier, density_guess=stationary)).density

    mapped = torch.func.vmap(density)(guess)
    batched = solver.solve(ergodic_problem(supplier, density_guess=guess)).density

    torch.testing.assert_close(
        mapped,
        batched,
        rtol=rounding_tolerance(torch.float64),
        atol=rounding_tolerance(torch.float64),
    )
    assert float((batched[0] - batched[1]).abs().amax()) > 1e-6


def test_an_ergodic_solve_from_a_guess_preserves_device_and_dtype(
    device: torch.device, dtype: torch.dtype
) -> None:
    supplier = NETWORKS["tree"]
    guess = low_stationary_guess(len(supplier)).to(device=device, dtype=dtype)
    solver = GaussSeidelSolver(UNROLLED_ERGODIC_NODES, **UNROLLED)

    result = solver.solve(
        ergodic_problem(supplier, dtype=dtype, device=device, density_guess=guess)
    )

    for name in ERGODIC_FIELDS:
        field = getattr(result, name)
        assert field.dtype == dtype, name
        assert field.device.type == device.type, name
        assert bool(field.isfinite().all()), name


@pytest.mark.slow
def test_gradients_with_respect_to_an_ergodic_guess_are_correct() -> None:
    grid = Grid(lower=-2.3, upper=2.7, size=5)
    points = grid.points(dtype=torch.float64)
    density = torch.exp(-0.5 * (points - 0.4) ** 2)
    density = density / midpoint(density, spacing=grid.spacing)
    inputs = (
        torch.stack([density, density.flip(-1)]).requires_grad_(),
        torch.tensor([0.9, 0.8], dtype=torch.float64, requires_grad=True),
    )

    def solve(guess: torch.Tensor, fill: torch.Tensor) -> tuple[torch.Tensor, ...]:
        problem = ErgodicProblem(
            hamiltonian=LinearQuadraticHamiltonian(
                torch.tensor([1.0, 1.5], dtype=torch.float64),
                torch.tensor([0.5, 0.8], dtype=torch.float64),
                torch.tensor([2.0, 1.0], dtype=torch.float64),
            ),
            grid=grid,
            demand=torch.tensor([0.3, 0.6], dtype=torch.float64),
            volatility=torch.tensor([0.6, 0.5], dtype=torch.float64),
            coupling_cost=MeanTargetCouplingCost(1.5, 0.5, dtype=torch.float64),
            fill_factor=fill,
            network=SupplyNetwork([None, 0]),
            density_guess=guess,
        )
        solver = GaussSeidelSolver(
            ErgodicSolver(max_iter=1, tol=1e-300, check_interval=5),
            max_iter=1,
            tol=1e-300,
        )
        result = solver.solve(problem)
        return tuple(getattr(result, name) for name in ERGODIC_FIELDS)

    assert gradcheck(solve, inputs)
    assert gradgradcheck(solve, inputs)
    # The values are normalised to sum to zero, so the dependence on the
    # guess of each node is read from the ergodic constants.
    *_, constant = solve(*inputs)
    (gradient,) = torch.autograd.grad(constant.sum(), inputs[0])
    assert bool((gradient.abs().amax(dim=-1) > 1e-3).all()), gradient


def test_an_ergodic_guess_adds_no_host_sync(
    host_sync_counter: HostSyncCounter,
) -> None:
    supplier = NETWORKS["tree"]
    guess = low_stationary_guess(len(supplier))

    with host_sync_counter() as never:
        GaussSeidelSolver(UNROLLED_ERGODIC_NODES, **UNROLLED).solve(
            ergodic_problem(supplier, density_guess=guess)
        )

    assert never == []


# Options.


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"relaxation": 0.0}, ValueError, "relaxation"),
        ({"relaxation": 1.1}, ValueError, "relaxation"),
        ({"acceleration": "invalid"}, ValueError, "acceleration"),
        ({"acceleration": True}, TypeError, "acceleration"),
        ({"max_iter": 0}, ValueError, "max_iter"),
        ({"max_iter": 2.0}, TypeError, "max_iter"),
        ({"tol": 0.0}, ValueError, "tol"),
        ({"tol": float("nan")}, ValueError, "tol"),
        ({"check_interval": 0}, ValueError, "check_interval"),
    ],
)
def test_options_are_validated(
    options: dict[str, Any], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        GaussSeidelSolver(NODE_SOLVER, **options)


def test_a_node_solver_of_another_type_is_rejected() -> None:
    with pytest.raises(TypeError, match="solver to be a Solver"):
        GaussSeidelSolver(nn.Identity())  # type: ignore[arg-type]


def test_a_problem_of_another_type_is_rejected() -> None:
    with pytest.raises(TypeError, match="FiniteHorizonProblem or an ErgodicProblem"):
        SOLVER.solve(torch.zeros(3))  # type: ignore[arg-type]


def test_a_problem_that_the_node_solver_does_not_solve_is_rejected() -> None:
    with pytest.raises(TypeError, match="problem to be a FiniteHorizonProblem"):
        SOLVER.solve(ergodic_problem(NETWORKS["serial"]))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="problem to be an ErgodicProblem"):
        ERGODIC_SOLVER.solve(network_problem(NETWORKS["serial"]))  # type: ignore[arg-type]


def test_a_problem_without_a_network_is_rejected() -> None:
    problem = network_problem([None], network=None)

    with pytest.raises(ValueError, match="the problem has none"):
        SOLVER.solve(problem)
    with pytest.raises(ValueError, match="the problem has none"):
        ERGODIC_SOLVER.solve(ergodic_problem([None], network=None))


def test_repr_shows_the_node_solver_and_the_options() -> None:
    text = repr(GaussSeidelSolver(FixedPointSolver(), max_iter=7))

    assert text.startswith(
        "GaussSeidelSolver(\n  relaxation=1.0, acceleration=None, "
        "max_iter=7, tol=1e-08, check_interval=1\n"
    )
    assert "(solver): FixedPointSolver(" in text
    adaptive = GaussSeidelSolver(
        FixedPointSolver(), relaxation=0.6, acceleration="aitken"
    )
    assert repr(adaptive).startswith(
        "GaussSeidelSolver(\n  relaxation=0.6, acceleration='aitken', "
    )


def test_sweeps_report_a_supplier_whose_customers_truncate_the_grid() -> None:
    # The case of D228: on [-4, 8] the root has three leaves of demand 1
    # and a backlog cost of 0.5. Its stockouts leave the leaves short, the
    # densities pile up at the ends, and the sweeps alternate without
    # converging. The node solver says why (issue #73).
    float64 = torch.float64
    problem = ErgodicProblem(
        hamiltonian=OrderRateHamiltonian(
            1.0,
            0.5,
            torch.tensor([0.5, 1.0, 1.0, 1.0], dtype=float64),
            dtype=float64,
        ),
        grid=Grid(lower=-4.0, upper=8.0, size=49),
        demand=torch.tensor([0.0, 1.0, 1.0, 1.0], dtype=float64),
        volatility=0.5,
        network=SupplyNetwork([None, 0, 0, 0]),
    )
    solver = GaussSeidelSolver(
        ErgodicSolver(tol=1e-10, validate=True), tol=1e-9, max_iter=12
    )

    with pytest.warns(UserWarning, match="the grid truncates it"):
        result = solver.solve(problem)

    assert not bool(result.status.converged)
    ratios = result.relative_boundary_density()
    # The leaves pile up at the lower end and the root at the upper one.
    assert float(ratios[..., 1:, 0].min()) == pytest.approx(1.0, abs=1e-12)
    assert float(ratios[..., 0, 1]) == pytest.approx(1.0, abs=1e-12)


def test_sweeps_report_a_node_whose_trajectory_the_grid_truncates() -> None:
    # A supplier and one leaf on [-4, 8]. Ordering at the demand 2 of the
    # leaf costs more than the largest backlog on the grid, so its density
    # reaches the lower end within the horizon. The node solver warns from
    # the level of the leaf in every sweep (issue #77).
    float64 = torch.float64
    grid = Grid(lower=-4.0, upper=8.0, size=49)
    points = grid.points(dtype=float64)
    density = torch.exp(-2.0 * (points - 1.0) ** 2)
    density = density / midpoint(density, spacing=grid.spacing)
    problem = FiniteHorizonProblem(
        hamiltonian=OrderRateHamiltonian(1.0, 0.5, 0.5, dtype=float64),
        grid=grid,
        time_grid=TimeGrid(horizon=4.0, steps=16),
        demand=torch.tensor([[0.0], [2.0]], dtype=float64),
        volatility=0.5,
        initial_density=density.expand(2, -1),
        network=SupplyNetwork([None, 0]),
    )
    solver = GaussSeidelSolver(
        FixedPointSolver(tol=1e-10, validate=True), tol=1e-9, max_iter=2
    )

    with pytest.warns(
        UserWarning, match="time point reaches 100% .* lower end"
    ) as caught:
        result = solver.solve(problem)

    assert len(caught) == 2
    ratios = result.relative_boundary_density()
    assert ratios.shape == (2, 17, 2)
    assert float(ratios[1, -1, 0]) == 1.0
    assert float(ratios[0].max()) < 1e-3


# Agreement with a simulation of finitely many firms.

# A root, node 1, with two customers, one of which supplies a fourth node,
# so the network has a chain of three tiers and a node with several
# customers, and its labels are not in level order. The game is solved on
# two refinements. The second halves the grid spacing and the time step of
# the first, so that a quantity of the first-order scheme can be
# extrapolated from the pair. The firms start nearer to zero than in the
# tests above, so that the stockouts of a supplier ration its customers
# from the first time step, and a population weight of one half keeps the
# demand of the upper tiers of the order of that of the leaves.
FIRM_NETWORK: list[int | None] = [1, None, 1, 0]
FIRM_GRIDS = (
    Grid(lower=-8.0, upper=8.0, size=161),
    Grid(lower=-8.0, upper=8.0, size=321),
)
FIRM_TIME_GRIDS = (TimeGrid(horizon=1.0, steps=20), TimeGrid(horizon=1.0, steps=40))
# The sweeps stop when the fill factor changes by less than 5e-4, which
# moves the compared quantities by far less than the band of the simulation.
FIRM_SOLVER = GaussSeidelSolver(NewtonSolver(tol=1e-8), tol=5e-4)
RISK_FIELDS = ("stockout_probability", "expected_backlog", "expected_order_rate")


def refined_problem(level: int, *, rationing: bool) -> FiniteHorizonProblem:
    """Return the game of the firms on refinement `level` of the grids."""
    grid = FIRM_GRIDS[level]
    points = grid.points(dtype=torch.float64)
    return network_problem(
        FIRM_NETWORK,
        grid=grid,
        time_grid=FIRM_TIME_GRIDS[level],
        initial_density=gaussian_density(points, grid.spacing, mean=0.5, deviation=1.0),
        population_weight=0.5,
        rationing=rationing,
    )


@functools.cache
def refined_solution(level: int, *, rationing: bool) -> FiniteHorizonResult:
    """Return the equilibrium of `refined_problem`, shared by the tests below.

    `rationing` has no default, because `functools.cache` would keep a
    call with the default and a call with the value apart and solve twice.
    """
    result = FIRM_SOLVER.solve(refined_problem(level, rationing=rationing))
    assert bool(result.status.converged)
    return result


def risk(level: int, *, rationing: bool) -> dict[str, torch.Tensor]:
    """Return the stockouts, the backlog and the orders of `refined_solution`.

    Each is the expectation under the density at every time point, shape
    `(V, Nt + 1)`, named as the fields of `FirmSimulation`.
    """
    grid = FIRM_GRIDS[level]
    result = refined_solution(level, rationing=rationing)
    density = result.density
    return {
        "stockout_probability": lower_partial_moment(density, 0.0, grid=grid),
        "expected_backlog": lower_partial_moment(density, 0.0, grid=grid, order=1),
        "expected_order_rate": midpoint(
            result.order_rate * density, spacing=grid.spacing
        ),
    }


def simulate_equilibrium(
    level: int,
    *,
    rationing: bool,
    num_firms: int,
    num_replications: int,
    seed: int,
    device: str = "cpu",
) -> FirmSimulation:
    """Simulate firms that play the order rate of `refined_solution`.

    With `rationing` the firms are served by random matching. Two
    Euler-Maruyama steps are taken per time step on both levels, so that
    level 1 also halves the step of the simulation. The simulation runs in
    float32, in which the normal variates are drawn four times faster, and
    its sample means are returned in float64.
    """
    problem = refined_problem(level, rationing=rationing)
    single = {
        name: tensor.to(device, torch.float32)
        for name, tensor in (
            ("order_rate", refined_solution(level, rationing=rationing).order_rate),
            ("initial_density", problem.initial_density),
            ("demand", problem.demand),
            ("volatility", problem.volatility),
            ("fill_factor", problem.fill_factor),
            ("population_weight", problem.population_weight),
        )
    }
    simulation = simulate_firms(
        **single,
        supplier=FIRM_NETWORK,
        lower=problem.grid.lower,
        spacing=problem.grid.spacing,
        step_size=problem.time_grid.step_size,
        rationing=rationing,
        num_firms=num_firms,
        num_replications=num_replications,
        substeps=2,
        generator=torch.Generator(device).manual_seed(seed),
    )
    return FirmSimulation(
        **{name: getattr(simulation, name).double() for name in RISK_FIELDS}
    )


@functools.cache
def simulated_firms(level: int) -> FirmSimulation:
    """Return 64 independent systems of 4096 rationed firms per node."""
    return simulate_equilibrium(
        level, rationing=True, num_firms=4096, num_replications=64, seed=level
    )


def extrapolated(coarse: torch.Tensor, fine: torch.Tensor) -> torch.Tensor:
    r"""Return the Richardson extrapolation of a first-order quantity.

    With an error $C \delta + O(\delta^2)$ on the coarse level and
    $C \delta / 2 + O(\delta^2)$ on the fine one, twice the fine value minus
    the coarse value has an error $O(\delta^2)$.

    Args:
        coarse: Values at the time points of level 0, shape `(..., Nt + 1)`.
        fine: Values at the time points of level 1, shape `(..., 2 Nt + 1)`.

    Returns:
        The extrapolated values at the time points of level 0.
    """
    return 2.0 * fine[..., ::2] - coarse


def firm_band(name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the extrapolated mean of a field of the firms and its band.

    Replication `r` of level 1 is paired with replication `r` of level 0.
    The two runs are independent, so the extrapolated samples are
    independent as well, and their spread gives the band.
    """
    return confidence_band(
        extrapolated(
            getattr(simulated_firms(0), name), getattr(simulated_firms(1), name)
        )
    )


@pytest.mark.slow
def test_simulated_firms_agree_with_the_equilibrium_of_the_network() -> None:
    # The scheme is of first order in the grid spacing and the time step,
    # and the firms play the order rate of the same solve with a first-order
    # bias of their own, so both sides are extrapolated from the two levels
    # (Talay and Tubaro, 1990). What is left between them is the statistical
    # error of the simulation, measured over its replications, and a
    # remainder of second order, measured below half a standard error with
    # four million firms per node.
    for level in (0, 1):
        # The firms move on the real line, so the grid must hold the density.
        ends = refined_solution(level, rationing=True).relative_boundary_density()
        assert float(ends.amax()) < 1e-3

    for name in RISK_FIELDS:
        mean, width = firm_band(name)
        limit = extrapolated(
            risk(0, rationing=True)[name], risk(1, rationing=True)[name]
        )
        gap = (mean - limit).abs()
        assert bool((gap <= width).all()), name


@pytest.mark.slow
def test_simulated_firms_reject_the_equilibrium_without_rationing() -> None:
    # The firms are rationed by matching, which no density enters. The
    # equilibrium of the same game without rationing must lie outside their
    # band, or the comparison above could not tell the two apart.
    for name in RISK_FIELDS:
        mean, width = firm_band(name)
        limit = extrapolated(
            risk(0, rationing=False)[name], risk(1, rationing=False)[name]
        )
        gap = (mean - limit).abs()
        assert bool((gap > 2.0 * width).any()), name


# Populations whose gap to the mean field limit is fitted, and independent
# batches of replications, each of which gives one estimate of the exponent.
POPULATIONS = (4, 16, 64, 256, 1024)
BATCHES_OF_FIRMS = 32


def exponents(populations: Sequence[int], gaps: torch.Tensor) -> torch.Tensor:
    """Return the least-squares slope of log gap against log population.

    Args:
        populations: Numbers of firms per node.
        gaps: Positive gaps with the populations along the first dimension.

    Returns:
        The slopes, with the remaining shape of `gaps`.
    """
    logarithms = torch.tensor(populations, dtype=gaps.dtype).log()
    centred = logarithms - logarithms.mean()
    weights = centred / centred.square().sum()
    return torch.einsum("n,n...->...", weights, gaps.log())


@pytest.mark.slow
@pytest.mark.parametrize("rationing", [False, True])
def test_the_gap_of_the_firms_decays_like_the_square_root_of_their_number(
    rationing: bool,
) -> None:
    # Without rationing the firms interact through the mean order of their
    # customers, a Lipschitz function of the inventories, and the
    # root-mean-square gap to the mean field limit is of the order N^(-1/2)
    # (Sznitman, 1991). The matching reads the indicator of a stock above
    # zero, which that theorem does not cover. Bossy and Talay (1996) prove
    # the same rate for a system whose interaction kernel is the Heaviside
    # function. A part of the gap that decays more slowly would flatten the
    # slope over these populations, which span a factor of 256.
    #
    # The limit is a system of 2^18 firms with the same feedback, grid and
    # step, so the discretisation error cancels and only the number of firms
    # is measured. The test above compares that system with the equilibrium.
    batch = 32
    limit, *systems = (
        simulate_equilibrium(
            0,
            rationing=rationing,
            num_firms=num_firms,
            num_replications=num_replications,
            seed=num_firms,
        )
        for num_firms, num_replications in (
            (2**18, 1),
            *((number, BATCHES_OF_FIRMS * batch) for number in POPULATIONS),
        )
    )

    for name in RISK_FIELDS:
        # The mean square over the replications of a batch and over time,
        # per population, batch and node. Every population has as many
        # replications as the others, so the bias of the logarithm of a
        # sample mean is the same for all of them and leaves the slope alone.
        gaps = torch.stack(
            [
                (getattr(system, name) - getattr(limit, name))
                .square()
                .unflatten(0, (BATCHES_OF_FIRMS, batch))
                .mean(dim=(1, 3))
                .sqrt()
                for system in systems
            ]
        )
        slope, width = confidence_band(exponents(POPULATIONS, gaps))
        assert bool((width < 0.05).all()), name
        assert bool(((slope + 0.5).abs() <= width).all()), name


@pytest.mark.gpu
@pytest.mark.slow
def test_the_bias_of_the_firms_decays_like_the_inverse_of_their_number() -> None:
    # The expectation of a sample mean differs from its limit only through
    # the interaction. For smooth interactions this bias is of the order 1/N
    # (Bencheikh and Jourdain, 2019). It is small here, about 0.01 / N in
    # the expected backlog averaged over the nodes, so the test needs
    # 10^7 firms per node and population, which take a GPU a few seconds.
    batches = 32
    firms = {2: 2**18, 8: 2**19, 2**18: 2**18}
    means = {
        number: torch.stack(
            [
                simulate_equilibrium(
                    0,
                    rationing=True,
                    num_firms=number,
                    num_replications=total // number,
                    seed=batches * number + index,
                    device="cuda",
                )
                .expected_backlog[..., -1]
                .mean()
                for index in range(batches)
            ]
        ).cpu()
        for number, total in firms.items()
    }
    few, more, limit = means.values()

    # Every combination is linear in the sample means, so its batches are
    # independent samples of its expectation.
    bias, width = confidence_band(few - limit)
    assert float(bias) > float(width)
    # N times the bias is the same for 2 and 8 firms.
    difference, width = confidence_band(2.0 * (few - limit) - 8.0 * (more - limit))
    assert abs(float(difference)) <= float(width)
    # The square root of N times the bias is not.
    difference, width = confidence_band(
        math.sqrt(2.0) * (few - limit) - math.sqrt(8.0) * (more - limit)
    )
    assert float(difference) > float(width)
