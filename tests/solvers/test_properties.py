"""Properties that every solver of a game satisfies, on one node and on a network.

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

The second half puts the same games on supply networks, drawn as random
trees with labels in any order, and solves them with two sweeps of
`GaussSeidelSolver` around `FixedPointSolver`, `NewtonSolver` and
`ErgodicSolver` (`NETWORK_CASES`). Every node keeps its mass and its sign,
one sweep without rationing equals the solve node by node from the leaves
to the root, the solution follows a relabelling of the nodes, and a batch
in any one argument of the problem equals the looped solves. A batch of
networks equals the looped solves with one and with two batch dimensions,
around every solver of `SOLVERS` as well (`BATCH_CASES`), since the chunks
and Aitken's rule act on the scenarios. The finite-horizon node solvers run
a fixed number of iterations, as above. `ErgodicSolver` runs to its
tolerance instead. Two of its iterations from the start leave the value far
from the solution, where a change of the demand by rounding moved it by
$10^{-8}$, while converged solves agreed to $10^{-14}$.
`ContinuationSolver` needs a batch dimension and solves its points one from
another, so `test_continuation.py` checks it against a loop over the points.
"""

import dataclasses
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
import torch
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from meanflux import (
    ErgodicProblem,
    ErgodicResult,
    ErgodicSolver,
    FiniteHorizonProblem,
    FiniteHorizonResult,
    FixedPointSolver,
    GaussSeidelSolver,
    LocalCouplingCost,
    NewtonSolver,
)
from meanflux.core import Solver
from meanflux.numerics import midpoint
from tests.instances import (
    BATCHES,
    CONGESTED_CHAIN,
    INSTANCES,
    NETWORK_BATCHES,
    NETWORK_INSTANCES,
    Instance,
    NetworkInstance,
    batch_key,
    batched_ergodic_network_problem,
    batched_network_problem,
    batched_problem,
    network_key,
    rebuilt,
    with_density_guess,
)
from tests.oracles import sequential_network_solution
from tests.strategies import (
    EXAMPLES,
    batches,
    instances,
    network_batches,
    network_instances,
    replay,
)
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


# Networks.

NetworkProblem = FiniteHorizonProblem | ErgodicProblem
NetworkResult = FiniteHorizonResult | ErgodicResult
NetworkBuilder = Callable[..., NetworkProblem]


@dataclasses.dataclass(frozen=True)
class NetworkCase:
    """A node solver with the builder of the network problems it solves.

    Attributes:
        node_solver: Solver of the levels of the network.
        build: Builder of a problem from network instances and a batch shape.
        to_tolerance: Whether the node solver runs to its tolerance, so that
            two solves are compared only when every node is solved.
    """

    node_solver: Solver[Any, Any]
    build: NetworkBuilder
    to_tolerance: bool = False

    def sweeps(self, count: int = 2) -> GaussSeidelSolver[Any, Any]:
        """Return the solver of `count` sweeps, whose tolerance is never reached.

        Every scenario runs every sweep, and the second one reads the
        stockouts of the first.
        """
        return GaussSeidelSolver(self.node_solver, max_iter=count, tol=1e-300)

    def keep(self, result: NetworkResult, *, named: bool) -> None:
        """Keep a solve that can be compared with another one to rounding.

        The residual of a sweep is finite when the node solver converged on
        every level. A named network has to be solved, and a drawn one that
        is not is discarded.
        """
        if not self.to_tolerance:
            return
        solved = bool(torch.isfinite(result.status.residual).all())
        if named:
            assert solved
        else:
            assume(solved)


BATCH_CASES: dict[str, NetworkCase] = {
    **{
        name: NetworkCase(solver, batched_network_problem)
        for name, solver in SOLVERS.items()
    },
    "ErgodicSolver": NetworkCase(
        ErgodicSolver(), batched_ergodic_network_problem, to_tolerance=True
    ),
}
"""Every node solver with the builder of the network problems it solves."""

NETWORK_CASES = {
    name: BATCH_CASES[name]
    for name in ("FixedPointSolver", "NewtonSolver", "ErgodicSolver")
}
"""One case per node solver, for the properties that involve no batch."""

with_every_network_case = pytest.mark.parametrize(
    "case", NETWORK_CASES.values(), ids=NETWORK_CASES.keys()
)
with_every_batch_case = pytest.mark.parametrize(
    "case", BATCH_CASES.values(), ids=BATCH_CASES.keys()
)

# A network solve costs a node solve per level and sweep, so the network
# properties draw a third of the examples of the properties of one node.
NETWORK_EXAMPLES = max(1, EXAMPLES // 3)
FIELDS = ("value", "density", "order_rate")


def fields(result: NetworkResult) -> dict[str, torch.Tensor]:
    """Return the tensors of a result by name, without its status."""
    return {
        field.name: getattr(result, field.name)
        for field in dataclasses.fields(result)
        if field.name != "status"
    }


def assert_fields_close(
    actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor], message: str
) -> None:
    """Assert that two solutions differ by rounding only."""
    for name, tensor in expected.items():
        scale = 1.0 + float(tensor.abs().max())

        def describe(difference: str, name: str = name) -> str:
            return f"{name} of {message}: {difference}"

        torch.testing.assert_close(
            actual[name],
            tensor,
            rtol=0.0,
            atol=rounding_tolerance(torch.float64) * scale,
            msg=describe,
        )


@with_every_network_case
@given(instance=network_instances())
@settings(max_examples=NETWORK_EXAMPLES)
@replay("instance", NETWORK_INSTANCES)
def test_every_node_of_a_network_keeps_its_mass_and_sign(
    case: NetworkCase, instance: NetworkInstance
) -> None:
    result = case.sweeps().solve(case.build([instance], ()))

    mass = midpoint(result.density, spacing=instance.grid.spacing)
    torch.testing.assert_close(
        mass,
        torch.ones_like(mass),
        rtol=0.0,
        atol=rounding_tolerance(torch.float64),
    )
    assert bool((result.density >= 0).all())
    if instance.nodes[0].hamiltonian == "order_rate":
        assert bool((result.order_rate >= 0).all())


@with_every_batch_case
@given(group=network_batches())
@settings(max_examples=NETWORK_EXAMPLES)
@replay("group", NETWORK_BATCHES)
def test_batched_networks_equal_looped_solves(
    case: NetworkCase, group: tuple[NetworkInstance, ...]
) -> None:
    assert len({network_key(item) for item in group}) == 1
    solver = case.sweeps()
    alone = []
    for item in group:
        solved = solver.solve(case.build([item], ()))
        case.keep(solved, named=item.name != "drawn")
        alone.append(fields(solved))
    # One batch dimension, and two when the scenarios fill a matrix.
    shapes: list[tuple[int, ...]] = [(len(group),)]
    if len(group) % 2 == 0:
        shapes.append((2, len(group) // 2))

    for shape in shapes:
        result = solver.solve(case.build(group, shape))
        batched = fields(result)

        assert result.status.num_iterations.shape == shape
        for index, expected in enumerate(alone):
            position = (index,) if len(shape) == 1 else divmod(index, shape[1])
            assert_fields_close(
                {name: tensor[position] for name, tensor in batched.items()},
                expected,
                f"scenario {position} of the batch shape {shape}",
            )


@with_every_network_case
@given(instance=network_instances())
@settings(max_examples=NETWORK_EXAMPLES)
@replay("instance", NETWORK_INSTANCES)
def test_one_sweep_without_rationing_solves_a_network_from_the_leaves_to_the_root(
    case: NetworkCase, instance: NetworkInstance
) -> None:
    instance = replace(instance, rationing=False)
    size = instance.grid.size

    def solve_node(node: int, orders: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # The node as a game of its own, with the orders of its customers
        # added to its demand. A stationary solution is a trajectory of one
        # time point.
        single = NetworkInstance(
            name="node",
            supplier=(None,),
            nodes=(instance.nodes[node],),
            population_weight=(1.0,),
            fill_factor=instance.fill_factor,
        )
        alone = case.build([single], ())
        solved = fields(
            case.node_solver.solve(
                rebuilt(alone, network=None, demand=alone.demand + orders)
            )
        )
        return tuple(solved[name].reshape(-1, size) for name in FIELDS)

    sweep = case.sweeps(1).solve(case.build([instance], ()))
    case.keep(sweep, named=instance.name != "drawn")
    result = fields(sweep)
    expected = sequential_network_solution(
        instance.supplier,
        solve_node,
        population_weight=instance.population_weight,
        spacing=instance.grid.spacing,
    )

    for node, solved in enumerate(expected):
        assert_fields_close(
            {name: result[name][node].reshape(-1, size) for name in FIELDS},
            dict(zip(FIELDS, solved, strict=True)),
            f"node {node}",
        )


@with_every_network_case
@given(instance=network_instances(), seed=st.integers(0, 2**31 - 1))
@settings(max_examples=NETWORK_EXAMPLES)
@replay("instance", NETWORK_INSTANCES, seed=0)
def test_relabelling_the_nodes_of_a_network_permutes_its_solution(
    case: NetworkCase, instance: NetworkInstance, seed: int
) -> None:
    generator = torch.Generator().manual_seed(seed)
    labels = torch.randperm(instance.num_nodes, generator=generator)
    solver = case.sweeps()

    solved = solver.solve(case.build([instance], ()))
    case.keep(solved, named=instance.name != "drawn")
    result = fields(solved)
    renamed = fields(
        solver.solve(case.build([instance.relabelled(labels.tolist())], ()))
    )

    # Node `v` of the network is node `labels[v]` of the renamed one.
    assert_fields_close(
        {name: tensor[labels] for name, tensor in renamed.items()},
        result,
        f"the nodes renamed {labels.tolist()}",
    )


# A batch in one argument of the problem.

FACTORS = torch.tensor([1.0, 1.25], dtype=torch.float64)


def changed(problem: NetworkProblem, name: str, factor: torch.Tensor | float) -> Any:
    """Return the argument `name` of `problem`, changed by `factor`.

    A Python number gives an argument of the shape that `problem` holds. A
    tensor of shape `(B,)` gives the argument a leading batch dimension,
    whose entry `b` is the argument changed by `factor[b]`, so the batched
    argument and the looped ones come from one formula.
    """

    def along(rank: int) -> torch.Tensor | float:
        if isinstance(factor, float):
            return factor
        return factor.reshape(-1, *[1] * rank)

    def mixed(density: torch.Tensor) -> torch.Tensor:
        # A mixture with the mirrored density, which keeps the mass.
        weight = along(density.dim()) - 1.0
        return (1.0 - weight) * density + weight * density.flip(-1)

    nodes, size = problem.num_nodes, problem.grid.size
    points = problem.grid.points(dtype=torch.float64)
    if name == "hamiltonian":
        hamiltonian = problem.hamiltonian
        others = [
            tensor
            for key, tensor in hamiltonian.named_buffers()
            if key != "ordering_cost"
        ]
        ordering_cost = hamiltonian.get_buffer("ordering_cost")
        return type(hamiltonian)(ordering_cost * along(1), *others)
    if name == "coupling_cost":
        coupling = problem.coupling_cost
        assert isinstance(coupling, LocalCouplingCost)
        return LocalCouplingCost(coupling.congestion_cost * along(1))
    if name == "demand" and isinstance(problem, FiniteHorizonProblem):
        # A path in time, 20% higher at the horizon than at the start.
        ramp = 1.0 + 0.2 * problem.time_grid.times(dtype=torch.float64)
        return problem.demand * along(2) * ramp / problem.time_grid.horizon
    if name == "fill_factor":
        fill = problem.fill_factor
        return fill * (2.0 - along(fill.dim()))
    if name == "terminal_cost":
        cost = (0.1 * (points - 1.0) ** 2).expand(nodes, size)
        return along(2) * cost
    if name == "density_guess":
        # Off the centre of the grid, so that the mirrored density differs.
        density = torch.exp(-0.5 * (points - 3.0) ** 2)
        density = density / midpoint(density, spacing=problem.grid.spacing)
        if isinstance(problem, FiniteHorizonProblem):
            return mixed(density.expand(nodes, problem.time_grid.steps + 1, size))
        return mixed(density.expand(nodes, size))
    if name == "initial_density":
        assert isinstance(problem, FiniteHorizonProblem)
        return mixed(problem.initial_density)
    tensor: torch.Tensor = getattr(problem, name)
    return tensor * along(tensor.dim())


ERGODIC_ARGUMENTS = (
    "hamiltonian",
    "demand",
    "volatility",
    "coupling_cost",
    "fill_factor",
    "population_weight",
    "density_guess",
)
ARGUMENTS = (*ERGODIC_ARGUMENTS, "initial_density", "terminal_cost")

ONE_ARGUMENT = [
    pytest.param(case, name, id=f"{key}-{name}")
    for key, case in NETWORK_CASES.items()
    for name in (
        ERGODIC_ARGUMENTS
        if case.build is batched_ergodic_network_problem
        else ARGUMENTS
    )
]


@pytest.mark.parametrize(("case", "name"), ONE_ARGUMENT)
def test_a_batch_in_one_argument_of_a_network_equals_looped_solves(
    case: NetworkCase, name: str
) -> None:
    # Every other argument keeps the shape of one scenario, so the solver
    # has to broadcast it against the batched one at every level.
    problem = case.build([CONGESTED_CHAIN], ())
    solver = case.sweeps()

    result = solver.solve(rebuilt(problem, **{name: changed(problem, name, FACTORS)}))
    batched = fields(result)

    assert result.status.num_iterations.shape == FACTORS.shape
    for index, factor in enumerate(FACTORS.tolist()):
        alone = solver.solve(rebuilt(problem, **{name: changed(problem, name, factor)}))
        case.keep(alone, named=True)
        assert_fields_close(
            {key: tensor[index] for key, tensor in batched.items()},
            fields(alone),
            f"scenario {index} of a batch in {name}",
        )
    # The solve reads the argument, so the two scenarios differ.
    gap = (batched["density"][0] - batched["density"][1]).abs().max()
    assert float(gap) > 1e-6, name
