"""Tests for `meanflux.core.finite_horizon`."""

import dataclasses
import math
from collections.abc import Callable

import pytest
import torch
from torch import nn

from meanflux import (
    ErgodicResult,
    FiniteHorizonProblem,
    FiniteHorizonResult,
    Grid,
    LinearQuadraticHamiltonian,
    MeanTargetCouplingCost,
    OrderRateHamiltonian,
    SupplyNetwork,
    TimeGrid,
)
from meanflux.core import ConvergenceStatus, Hamiltonian
from tests.fixture_types import HostSyncCounter
from tests.oracles import gaussian_density

GRID = Grid(lower=-10.0, upper=30.0, size=81)
TIME_GRID = TimeGrid(horizon=2.0, steps=20)


def density(
    *, dtype: torch.dtype = torch.float64, device: torch.device | str = "cpu"
) -> torch.Tensor:
    """Return a Gaussian initial density on `GRID`, of mass one."""
    points = GRID.points(dtype=dtype, device=device)
    return gaussian_density(points, GRID.spacing, mean=5.0, deviation=2.0)


def hamiltonian(
    *, dtype: torch.dtype = torch.float64, device: torch.device | str = "cpu"
) -> Hamiltonian:
    return OrderRateHamiltonian(1.0, 0.1, 1.0, dtype=dtype, device=device)


def problem(**overrides: object) -> FiniteHorizonProblem:
    """Build a valid problem in float64 on the CPU, with some arguments replaced."""
    arguments: dict[str, object] = {
        "hamiltonian": hamiltonian(),
        "grid": GRID,
        "time_grid": TIME_GRID,
        "demand": 2.0,
        "volatility": 0.5,
        "initial_density": density(),
    }
    arguments.update(overrides)
    return FiniteHorizonProblem(**arguments)  # type: ignore[arg-type]


def test_holds_the_hamiltonian_as_a_submodule_and_the_grids_as_attributes() -> None:
    built = problem()

    assert dict(built.named_children()) == {"hamiltonian": built.hamiltonian}
    assert built.grid is GRID
    assert built.time_grid is TIME_GRID
    assert "grid=Grid(lower=-10.0, upper=30.0, size=81)" in repr(built)
    assert "time_grid=TimeGrid(horizon=2.0, steps=20)" in repr(built)


def test_coupling_cost_defaults_to_none() -> None:
    assert problem().coupling_cost is None


def test_holds_the_coupling_cost_as_a_submodule() -> None:
    coupling_cost = MeanTargetCouplingCost(2.0, 0.5, dtype=torch.float64)

    built = problem(coupling_cost=coupling_cost)

    assert dict(built.named_children()) == {
        "hamiltonian": built.hamiltonian,
        "coupling_cost": coupling_cost,
    }
    assert sorted(name for name, _ in built.named_buffers()) == [
        "coupling_cost.deviation_cost",
        "coupling_cost.mean_weight",
        "demand",
        "fill_factor",
        "hamiltonian.backlog_cost",
        "hamiltonian.holding_cost",
        "hamiltonian.ordering_cost",
        "initial_density",
        "population_weight",
        "terminal_cost",
        "volatility",
    ]


def test_to_moves_the_coupling_cost_with_the_problem() -> None:
    built = problem(
        coupling_cost=MeanTargetCouplingCost(2.0, 0.5, dtype=torch.float64)
    ).to(torch.float32)

    assert built.coupling_cost is not None
    assert built.coupling_cost.deviation_cost.dtype == torch.float32
    assert built.demand.dtype == torch.float32


def test_python_numbers_take_the_dtype_and_device_of_the_density(
    device: torch.device, dtype: torch.dtype
) -> None:
    built = problem(
        hamiltonian=hamiltonian(dtype=dtype, device=device),
        initial_density=density(dtype=dtype, device=device),
    )

    for name in (
        "demand",
        "volatility",
        "terminal_cost",
        "fill_factor",
        "population_weight",
    ):
        tensor = getattr(built, name)
        assert tensor.dtype == dtype, name
        assert tensor.device.type == device.type, name
    assert built.demand.item() == 2.0
    assert built.volatility.item() == 0.5
    assert built.fill_factor.item() == 1.0
    assert built.population_weight.item() == 1.0


def test_terminal_cost_defaults_to_zero_on_the_grid() -> None:
    built = problem()

    assert torch.equal(built.terminal_cost, torch.zeros(GRID.size, dtype=torch.float64))


def test_tensors_are_registered_as_given() -> None:
    volatility = torch.tensor([0.5], dtype=torch.float64)
    terminal_cost = torch.zeros(1, GRID.size, dtype=torch.float64)
    initial_density = density()
    built = problem(
        volatility=volatility,
        initial_density=initial_density,
        terminal_cost=terminal_cost,
    )

    assert built.volatility is volatility
    assert built.initial_density is initial_density
    assert built.terminal_cost is terminal_cost


def test_parameters_are_the_set_a_calibration_optimises() -> None:
    demand = nn.Parameter(torch.tensor([[2.0]], dtype=torch.float64))
    backlog_cost = nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
    built = problem(
        demand=demand,
        hamiltonian=OrderRateHamiltonian(1.0, 0.1, backlog_cost, dtype=torch.float64),
    )

    assert dict(built.named_parameters()) == {
        "demand": demand,
        "hamiltonian.backlog_cost": backlog_cost,
    }
    assert sorted(name for name, _ in built.named_buffers()) == [
        "fill_factor",
        "hamiltonian.holding_cost",
        "hamiltonian.ordering_cost",
        "initial_density",
        "population_weight",
        "terminal_cost",
        "volatility",
    ]


def test_state_dict_round_trips_every_tensor() -> None:
    source = problem(volatility=torch.tensor([0.7], dtype=torch.float64))
    target = problem(volatility=torch.tensor([0.1], dtype=torch.float64))

    target.load_state_dict(source.state_dict())

    assert sorted(source.state_dict()) == [
        "demand",
        "fill_factor",
        "hamiltonian.backlog_cost",
        "hamiltonian.holding_cost",
        "hamiltonian.ordering_cost",
        "initial_density",
        "population_weight",
        "terminal_cost",
        "volatility",
    ]
    assert target.volatility.item() == 0.7


def test_batch_shape_is_empty_for_one_scenario() -> None:
    assert problem().batch_shape == torch.Size([])


def test_batch_shape_broadcasts_every_tensor_with_the_hamiltonian() -> None:
    built = problem(
        hamiltonian=OrderRateHamiltonian(
            torch.ones(2, 1, dtype=torch.float64), 0.1, 1.0, dtype=torch.float64
        ),
        volatility=torch.full((1, 1), 0.5, dtype=torch.float64),
        initial_density=density().expand(3, 1, 1, GRID.size),
    )

    assert built.batch_shape == torch.Size([3, 2])


def test_batch_shape_includes_the_coupling_cost() -> None:
    built = problem(
        coupling_cost=MeanTargetCouplingCost(
            torch.ones(4, 1, dtype=torch.float64), 0.5, dtype=torch.float64
        )
    )

    assert built.batch_shape == torch.Size([4])


def test_scenario_tensors_flatten_the_batch_of_every_batched_tensor() -> None:
    ordering_cost = torch.tensor([[1.0], [2.0]], dtype=torch.float64)
    deviation_cost = torch.arange(1.0, 4.0, dtype=torch.float64).reshape(3, 1, 1)
    initial = density().expand(3, 1, 1, GRID.size)
    built = problem(
        hamiltonian=OrderRateHamiltonian(ordering_cost, 0.1, 1.0, dtype=torch.float64),
        volatility=torch.full((1, 1), 0.5, dtype=torch.float64),
        initial_density=initial,
        coupling_cost=MeanTargetCouplingCost(deviation_cost, 0.5, dtype=torch.float64),
    )

    tensors = built._scenario_tensors()

    # Unbatched tensors broadcast against any selection and are left out.
    assert sorted(tensors) == [
        "coupling_cost.deviation_cost",
        "hamiltonian.ordering_cost",
        "initial_density",
        "volatility",
    ]
    # Scenario 2 i + j of the flattened batch (3, 2) is element (i, j).
    assert torch.equal(tensors["hamiltonian.ordering_cost"], ordering_cost.repeat(3, 1))
    assert torch.equal(
        tensors["coupling_cost.deviation_cost"],
        deviation_cost.expand(3, 2, 1).reshape(6, 1),
    )
    assert tensors["volatility"].shape == (6, 1)
    assert torch.equal(tensors["initial_density"], density().expand(6, 1, -1))


def test_scenario_tensors_are_views_of_tensors_with_the_whole_batch() -> None:
    initial = density().repeat(4, 1, 1)
    built = problem(initial_density=initial)

    tensors = built._scenario_tensors()

    assert tensors["initial_density"].data_ptr() == initial.data_ptr()
    assert tensors["initial_density"].shape == (4, 1, GRID.size)


def test_works_with_the_linear_quadratic_hamiltonian() -> None:
    built = problem(
        hamiltonian=LinearQuadraticHamiltonian(1.0, 0.5, 5.0, dtype=torch.float64)
    )

    assert built.batch_shape == torch.Size([])


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("hamiltonian", nn.Identity(), "hamiltonian to be a Hamiltonian"),
        ("grid", TIME_GRID, "grid to be a Grid"),
        ("time_grid", GRID, "time_grid to be a TimeGrid"),
        ("initial_density", [0.0, 1.0], "initial_density to be a Tensor"),
        ("terminal_cost", 0.0, "terminal_cost to be a Tensor or None"),
        ("coupling_cost", nn.Identity(), "coupling_cost to be a CouplingCost or None"),
        ("demand", "2", "demand to be a Python real number"),
    ],
)
def test_rejects_arguments_of_the_wrong_type(
    name: str, value: object, message: str
) -> None:
    with pytest.raises(TypeError, match=message):
        problem(**{name: value})


def test_rejects_a_python_number_that_is_not_finite() -> None:
    with pytest.raises(ValueError, match="volatility to be finite"):
        problem(volatility=math.inf)


@pytest.mark.parametrize(
    ("name", "make"),
    [
        ("volatility", lambda: torch.ones(2, 3, dtype=torch.float64)),
        ("population_weight", lambda: torch.ones(2, dtype=torch.float64)),
        (
            "hamiltonian.ordering_cost",
            lambda: OrderRateHamiltonian(
                torch.ones(3, dtype=torch.float64), 0.1, 1.0, dtype=torch.float64
            ),
        ),
        (
            "coupling_cost.mean_weight",
            lambda: MeanTargetCouplingCost(
                1.0, torch.ones(2, dtype=torch.float64), dtype=torch.float64
            ),
        ),
    ],
)
def test_rejects_coefficients_of_another_number_of_nodes(
    name: str, make: Callable[[], object]
) -> None:
    argument = name.split(".")[0]
    with pytest.raises(ValueError, match=rf"{name} of shape \(\*batch, 1\)"):
        problem(**{argument: make()})


@pytest.mark.parametrize(
    "shape",
    [(), (GRID.size + 1,), (2, GRID.size), (1, GRID.size, 1)],
    ids=["scalar", "wrong-size", "two-nodes", "grid-not-last"],
)
def test_rejects_a_terminal_cost_that_does_not_live_on_the_grid(
    shape: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError, match=r"terminal_cost of shape \(\*batch, 1, 81\)"):
        problem(terminal_cost=torch.ones(shape, dtype=torch.float64))


@pytest.mark.parametrize(
    ("shape", "nodes"),
    [((), 1), ((GRID.size + 1,), 1), ((1, GRID.size, 1), GRID.size)],
    ids=["scalar", "wrong-size", "grid-not-last"],
)
def test_rejects_an_initial_density_that_does_not_live_on_the_grid(
    shape: tuple[int, ...], nodes: int
) -> None:
    # The node dimension of the density sets the number of nodes.
    expected = rf"initial_density of shape \(\*batch, {nodes}, 81\)"
    with pytest.raises(ValueError, match=expected):
        problem(initial_density=torch.ones(shape, dtype=torch.float64))


@pytest.mark.parametrize("name", ["demand", "fill_factor"])
@pytest.mark.parametrize(
    "shape",
    [(3,), (1, 2), (1, TIME_GRID.size + 1), (2, 1)],
    ids=["no-node-dimension", "two-points", "too-many-points", "two-nodes"],
)
def test_rejects_paths_of_another_shape(name: str, shape: tuple[int, ...]) -> None:
    expected = rf"{name} of shape \(\*batch, 1, 1\) or \(\*batch, 1, 21\)"
    with pytest.raises(ValueError, match=expected):
        problem(**{name: torch.full(shape, 0.5, dtype=torch.float64)})


@pytest.mark.parametrize("length", [1, TIME_GRID.size])
def test_accepts_paths_constant_or_with_one_value_per_time_point(length: int) -> None:
    demand = torch.linspace(1.0, 2.0, length, dtype=torch.float64).expand(3, 1, -1)
    fill = torch.full((1, length), 0.5, dtype=torch.float64)

    built = problem(demand=demand, fill_factor=fill)

    assert built.demand is demand
    assert built.fill_factor is fill
    assert built.batch_shape == torch.Size([3])


def test_scenario_tensors_include_the_paths() -> None:
    demand = torch.tensor([1.0, 2.0], dtype=torch.float64).reshape(2, 1, 1)
    built = problem(demand=demand, fill_factor=0.5)

    tensors = built._scenario_tensors()

    assert sorted(tensors) == ["demand"]
    assert torch.equal(tensors["demand"], demand)


def test_the_number_of_nodes_is_one_by_default() -> None:
    assert problem().num_nodes == 1


def test_the_number_of_nodes_follows_the_initial_density() -> None:
    built = problem(
        initial_density=density().expand(4, GRID.size),
        demand=torch.full((4, 1), 2.0, dtype=torch.float64),
        volatility=torch.full((4,), 0.5, dtype=torch.float64),
    )

    assert built.num_nodes == 4
    assert built.batch_shape == torch.Size([])


def test_holds_the_network_as_a_submodule_and_takes_its_number_of_nodes() -> None:
    network = SupplyNetwork([None, 0, 0])

    built = problem(network=network, initial_density=density().expand(3, GRID.size))

    assert built.network is network
    assert built.num_nodes == 3
    assert dict(built.named_children()) == {
        "hamiltonian": built.hamiltonian,
        "network": network,
    }
    # The buffers of the network are not persistent, so the state of the
    # problem does not depend on them.
    assert not any(name.startswith("network") for name in built.state_dict())


def test_network_defaults_to_none() -> None:
    assert problem().network is None


def test_rejects_a_network_of_another_size_than_the_density() -> None:
    with pytest.raises(
        ValueError, match=r"initial_density of shape \(\*batch, 3, 81\)"
    ):
        problem(
            network=SupplyNetwork([None, 0, 0]),
            initial_density=density().expand(2, GRID.size),
        )


def test_rejects_a_network_of_the_wrong_type() -> None:
    with pytest.raises(TypeError, match="network to be a SupplyNetwork or None"):
        problem(network=[None, 0])


def test_rationing_defaults_to_true_and_shows_with_a_network() -> None:
    alone = problem()
    networked = problem(
        network=SupplyNetwork([None, 0]),
        initial_density=density().expand(2, GRID.size),
        rationing=False,
    )

    assert alone.rationing is True
    assert "rationing" not in repr(alone)
    assert networked.rationing is False
    assert "rationing=False" in repr(networked)


def test_rejects_a_rationing_flag_that_is_not_a_bool() -> None:
    with pytest.raises(TypeError, match="rationing to be a bool"):
        problem(rationing=1)


def three_nodes() -> FiniteHorizonProblem:
    """Return a problem of three nodes with every kind of tensor."""
    return problem(
        hamiltonian=OrderRateHamiltonian(
            torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64),
            0.1,
            torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float64),
            dtype=torch.float64,
        ),
        demand=torch.arange(3.0, dtype=torch.float64).reshape(3, 1),
        fill_factor=torch.linspace(0.5, 1.0, 3 * TIME_GRID.size)
        .double()
        .reshape(3, -1),
        volatility=0.5,
        initial_density=density(),
        terminal_cost=torch.zeros(3, GRID.size, dtype=torch.float64),
        network=SupplyNetwork([None, 0, 0]),
        population_weight=torch.tensor([1.0, 0.5, 2.0], dtype=torch.float64),
    )


def test_node_tensors_select_the_node_dimension_of_every_kind() -> None:
    built = three_nodes()
    index = torch.tensor([2, 0])

    tensors = built._node_tensors(index)

    # Scalars and the shared initial density broadcast over any selection.
    assert sorted(tensors) == [
        "demand",
        "fill_factor",
        "hamiltonian.backlog_cost",
        "hamiltonian.ordering_cost",
        "population_weight",
        "terminal_cost",
    ]
    assert torch.equal(tensors["demand"], built.demand[[2, 0]])
    assert torch.equal(tensors["fill_factor"], built.fill_factor[[2, 0]])
    assert torch.equal(
        tensors["hamiltonian.backlog_cost"],
        built.get_buffer("hamiltonian.backlog_cost")[:, [2, 0]],
    )
    assert torch.equal(tensors["population_weight"], torch.tensor([2.0, 1.0]).double())
    assert tensors["terminal_cost"].shape == (2, GRID.size)


def test_independent_nodes_share_every_tensor_without_the_network() -> None:
    built = three_nodes()

    nodes = built._independent_nodes()

    assert nodes.network is None
    assert nodes.num_nodes == 3
    assert nodes.hamiltonian is built.hamiltonian
    assert nodes.initial_density.shape == (3, GRID.size)
    assert nodes.initial_density.data_ptr() == built.initial_density.data_ptr()
    for name in ("demand", "fill_factor", "population_weight", "terminal_cost"):
        assert getattr(nodes, name) is getattr(built, name), name


@pytest.mark.gpu
def test_rejects_a_network_on_another_device() -> None:
    with pytest.raises(ValueError, match="Expected the network on cpu"):
        problem(
            network=SupplyNetwork([None, 0], device="cuda"),
            initial_density=density().expand(2, GRID.size),
        )


def test_rejects_batch_shapes_that_do_not_broadcast() -> None:
    with pytest.raises(ValueError, match="do not broadcast"):
        problem(
            volatility=torch.full((2, 1), 0.5, dtype=torch.float64),
            initial_density=density().expand(3, 1, GRID.size),
        )


def test_rejects_a_hamiltonian_of_another_dtype() -> None:
    with pytest.raises(TypeError, match="one dtype"):
        problem(hamiltonian=hamiltonian(dtype=torch.float32))


def test_rejects_a_coupling_cost_of_another_dtype() -> None:
    with pytest.raises(TypeError, match="one dtype"):
        problem(coupling_cost=MeanTargetCouplingCost(2.0, 0.5, dtype=torch.float32))


def test_rejects_an_integer_density() -> None:
    with pytest.raises(TypeError, match="floating-point"):
        problem(initial_density=torch.ones(GRID.size, dtype=torch.int64))


@pytest.mark.gpu
def test_rejects_tensors_on_two_devices() -> None:
    with pytest.raises(ValueError, match="one device"):
        problem(initial_density=density(device="cuda"))


def test_checks_no_value_without_validate(host_sync_counter: HostSyncCounter) -> None:
    initial_density = density()
    with host_sync_counter() as syncs:
        problem(
            initial_density=-initial_density, volatility=torch.tensor([-1.0]).double()
        )

    assert syncs == []


def test_validation_reads_the_device_once_per_check(
    host_sync_counter: HostSyncCounter,
) -> None:
    with host_sync_counter() as syncs:
        problem(validate=True)

    # Six tensors checked for their range, then the mass of the density.
    assert syncs == ["__bool__"] * 7


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"demand": -1.0}, "demand to be finite and nonnegative"),
        ({"volatility": -0.5}, "volatility to be finite and nonnegative"),
        (
            {"volatility": torch.tensor([math.nan], dtype=torch.float64)},
            "volatility to be finite and nonnegative",
        ),
        (
            {"initial_density": density() - 1e-3},
            "initial_density to be finite and nonnegative",
        ),
        (
            {"initial_density": torch.full((GRID.size,), math.nan).double()},
            "initial_density to be finite and nonnegative",
        ),
        ({"initial_density": 2.0 * density()}, "mass 1"),
        (
            {"terminal_cost": torch.full((GRID.size,), math.inf).double()},
            r"terminal_cost to be finite\.",
        ),
        ({"fill_factor": 1.5}, r"fill_factor to be in \[0, 1\]"),
        ({"fill_factor": -0.1}, r"fill_factor to be in \[0, 1\]"),
        (
            {"fill_factor": torch.full((1, 1), math.nan).double()},
            r"fill_factor to be in \[0, 1\]",
        ),
        ({"population_weight": 0.0}, "population_weight to be finite and positive"),
    ],
    ids=[
        "negative-demand",
        "negative-volatility",
        "nan-volatility",
        "negative-density",
        "nan-density",
        "mass-two",
        "infinite-terminal-cost",
        "fill-above-one",
        "negative-fill",
        "nan-fill",
        "zero-population-weight",
    ],
)
def test_validation_rejects_values_out_of_range(
    overrides: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        problem(validate=True, **overrides)


def test_validation_accepts_the_extremes_of_every_range() -> None:
    problem(validate=True, demand=0.0, volatility=0.0, fill_factor=0.0)
    problem(validate=True, fill_factor=1.0)


def test_validation_checks_the_mass_of_every_scenario() -> None:
    scenarios = torch.stack([density(), 1.01 * density()]).unsqueeze(-2)

    with pytest.raises(ValueError, match="mass 1"):
        problem(validate=True, initial_density=scenarios)


@pytest.mark.parametrize(
    ("dtype", "accepted", "rejected"),
    [
        (torch.float64, 1e-9, 1e-7),
        (torch.float32, 1e-4, 1e-3),
        (torch.float16, 1e-2, 1e-1),
    ],
)
def test_the_mass_tolerance_follows_the_precision_of_the_density(
    dtype: torch.dtype, accepted: float, rejected: float
) -> None:
    def build(error: float) -> FiniteHorizonProblem:
        return FiniteHorizonProblem(
            hamiltonian=hamiltonian(dtype=dtype),
            grid=GRID,
            time_grid=TIME_GRID,
            demand=2.0,
            volatility=0.5,
            initial_density=((1.0 + error) * density()).to(dtype),
            validate=True,
        )

    build(accepted)
    with pytest.raises(ValueError, match="mass 1"):
        build(rejected)


# The guess of the density.


def guess(*batch: int, nodes: int = 1) -> torch.Tensor:
    """Return a trajectory of densities of mass one, `(*batch, nodes, Nt + 1, Nx)`."""
    points = GRID.points(dtype=torch.float64)
    trajectory = torch.stack(
        [
            gaussian_density(
                points, GRID.spacing, mean=3.0 + 0.2 * index, deviation=2.0
            )
            for index in range(TIME_GRID.size)
        ]
    )
    return trajectory.expand(*batch, nodes, -1, -1).clone()


def test_density_guess_defaults_to_none_and_is_no_tensor_of_the_problem() -> None:
    built = problem()

    assert built.density_guess is None
    assert "density_guess" not in built.state_dict()
    assert "density_guess" not in dict(built.named_buffers())


class GuessReader(nn.Module):
    """Module that returns the guess of the problem it holds."""

    def __init__(self, held: nn.Module) -> None:
        super().__init__()
        self.held = held

    def forward(self) -> object:
        return self.held.density_guess


def test_functional_call_swaps_a_guess_into_a_problem_built_without_one() -> None:
    built = problem()
    trajectory = guess()

    # The guess is registered as a buffer also when it is `None`, so that
    # `torch.func.functional_call` can replace it for the duration of a call.
    seen = torch.func.functional_call(
        GuessReader(built), {"held.density_guess": trajectory}, ()
    )

    assert seen is trajectory
    assert built.density_guess is None


def test_functional_call_swaps_another_guess_into_a_problem_with_one() -> None:
    first, second = guess(), guess().flip(-1)
    built = problem(density_guess=first)

    seen = torch.func.functional_call(
        GuessReader(built), {"held.density_guess": second}, ()
    )

    assert seen is second
    assert built.density_guess is first


def test_density_guess_is_registered_as_given() -> None:
    trajectory = guess()
    parameter = nn.Parameter(guess())

    assert problem(density_guess=trajectory).density_guess is trajectory
    assert "density_guess" in dict(problem(density_guess=trajectory).named_buffers())
    assert dict(problem(density_guess=parameter).named_parameters()) == {
        "density_guess": parameter
    }


def test_state_dict_round_trips_the_density_guess() -> None:
    source = problem(density_guess=guess())
    target = problem(density_guess=torch.zeros_like(guess()))

    target.load_state_dict(source.state_dict())

    assert target.density_guess is not None
    assert torch.equal(target.density_guess, guess())


def test_to_moves_the_density_guess_with_the_problem() -> None:
    built = problem(density_guess=guess()).to(torch.float32)

    assert built.density_guess is not None
    assert built.density_guess.dtype == torch.float32


def test_batch_shape_includes_the_density_guess() -> None:
    assert problem(density_guess=guess()).batch_shape == ()
    assert problem(density_guess=guess(4)).batch_shape == (4,)
    assert problem(
        volatility=torch.full((3, 1, 1), 0.5, dtype=torch.float64),
        density_guess=guess(4),
    ).batch_shape == (3, 4)


def test_scenario_tensors_include_a_batched_density_guess_as_a_view() -> None:
    trajectory = guess(4)
    built = problem(density_guess=trajectory)

    tensors = built._scenario_tensors()

    assert sorted(tensors) == ["density_guess"]
    assert tensors["density_guess"].data_ptr() == trajectory.data_ptr()
    assert tensors["density_guess"].shape == (4, 1, TIME_GRID.size, GRID.size)
    # A guess shared by every scenario broadcasts against any selection.
    assert (
        "density_guess"
        not in problem(
            volatility=torch.full((2, 1), 0.5, dtype=torch.float64),
            density_guess=guess(),
        )._scenario_tensors()
    )


def test_node_tensors_select_the_nodes_of_the_density_guess() -> None:
    trajectory = guess(2, nodes=3) * torch.tensor([1.0, 2.0, 3.0]).double().reshape(
        3, 1, 1
    )
    built = FiniteHorizonProblem(
        hamiltonian=hamiltonian(),
        grid=GRID,
        time_grid=TIME_GRID,
        demand=2.0,
        volatility=0.5,
        initial_density=density(),
        network=SupplyNetwork([None, 0, 0]),
        density_guess=trajectory,
    )

    tensors = built._node_tensors(torch.tensor([2, 0]))

    assert sorted(tensors) == ["density_guess"]
    assert torch.equal(tensors["density_guess"], trajectory[:, [2, 0]])


def test_independent_nodes_keep_the_density_guess() -> None:
    trajectory = guess(nodes=3)
    built = problem(network=SupplyNetwork([None, 0, 0]), density_guess=trajectory)

    assert built._independent_nodes().density_guess is trajectory
    assert problem()._independent_nodes().density_guess is None


def test_rejects_a_density_guess_that_is_not_a_tensor() -> None:
    with pytest.raises(TypeError, match="density_guess to be a Tensor or None"):
        problem(density_guess=[0.5])


@pytest.mark.parametrize(
    "shape",
    [
        (GRID.size,),
        (TIME_GRID.size, GRID.size),
        (1, TIME_GRID.steps, GRID.size),
        (1, TIME_GRID.size, GRID.size + 1),
        (2, TIME_GRID.size, GRID.size),
    ],
    ids=["one-density", "no-node-dimension", "one-point-short", "grid", "nodes"],
)
def test_rejects_a_density_guess_that_is_not_a_trajectory_of_the_nodes(
    shape: tuple[int, ...],
) -> None:
    expected = rf"density_guess of shape \(\*batch, 1, {TIME_GRID.size}, {GRID.size}\)"

    with pytest.raises(ValueError, match=expected):
        problem(density_guess=torch.zeros(shape, dtype=torch.float64))


def test_rejects_a_density_guess_of_another_dtype_or_batch_shape() -> None:
    with pytest.raises(TypeError, match="one dtype"):
        problem(density_guess=guess().float())
    with pytest.raises(ValueError, match="Batch shapes do not broadcast"):
        problem(
            volatility=torch.full((3, 1), 0.5, dtype=torch.float64),
            density_guess=guess(4),
        )


def test_checks_no_value_of_the_density_guess_without_validate(
    host_sync_counter: HostSyncCounter,
) -> None:
    with host_sync_counter() as syncs:
        problem(density_guess=-guess())

    assert syncs == []


def test_validation_reads_the_device_twice_for_the_density_guess(
    host_sync_counter: HostSyncCounter,
) -> None:
    with host_sync_counter() as syncs:
        problem(density_guess=guess(), validate=True)

    # The seven reads without a guess, then its range and its mass.
    assert syncs == ["__bool__"] * 9


def test_validation_rejects_a_density_guess_that_is_no_density() -> None:
    negative, heavy, undefined = guess(), guess(), guess()
    negative[0, 3, 7] = -1e-3
    heavy[0, 5] *= 1.01
    undefined[0, 2, 0] = math.nan

    with pytest.raises(ValueError, match="density_guess to be finite and nonnegative"):
        problem(density_guess=negative, validate=True)
    with pytest.raises(ValueError, match="density_guess of mass 1"):
        problem(density_guess=heavy, validate=True)
    with pytest.raises(ValueError, match="density_guess to be finite and nonnegative"):
        problem(density_guess=undefined, validate=True)


def test_result_is_a_frozen_record() -> None:
    trajectory = torch.zeros(1, TIME_GRID.size, GRID.size)
    status = ConvergenceStatus.start(torch.tensor(0.0), tol=1e-8)
    result = FiniteHorizonResult(
        value=trajectory, density=trajectory, order_rate=trajectory, status=status
    )

    with pytest.raises(dataclasses.FrozenInstanceError):
        result.value = trajectory  # type: ignore[misc]
    assert [field.name for field in dataclasses.fields(result)] == [
        "value",
        "density",
        "order_rate",
        "status",
    ]


def result_of(density: torch.Tensor) -> FiniteHorizonResult:
    """Return a result record that holds `density`, shape `(*batch, V, Nt + 1, Nx)`."""
    zeros = torch.zeros_like(density)
    return FiniteHorizonResult(
        value=zeros,
        density=density,
        order_rate=zeros,
        status=ConvergenceStatus.start(zeros[..., 0, 0, 0], tol=1e-8),
    )


def test_relative_boundary_density_divides_both_ends_by_the_peak_of_each_time(
    device: torch.device, dtype: torch.dtype
) -> None:
    # Two nodes at three time points. The first moves to the upper end, and
    # the second leaves the lower one.
    density = torch.tensor(
        [
            [
                [1.0, 2.0, 4.0, 2.0, 0.5],
                [0.0, 1.0, 3.0, 3.0, 3.0],
                [0.0, 0.0, 0.0, 1.0, 8.0],
            ],
            [
                [2.0, 2.0, 1.0, 1.0, 1.0],
                [1.0, 4.0, 1.0, 1.0, 0.0],
                [0.0, 1.0, 1.0, 1.0, 1.0],
            ],
        ],
        dtype=dtype,
        device=device,
    )

    ratios = result_of(density).relative_boundary_density()

    # Powers of two, so every ratio is exact in every dtype.
    expected = torch.tensor(
        [
            [[0.25, 0.125], [0.0, 1.0], [0.0, 1.0]],
            [[1.0, 0.5], [0.25, 0.0], [0.0, 1.0]],
        ],
        dtype=dtype,
        device=device,
    )
    assert ratios.shape == (2, 3, 2)
    assert ratios.dtype == dtype
    assert ratios.device == density.device
    torch.testing.assert_close(ratios, expected, rtol=0.0, atol=0.0)


def test_relative_boundary_density_of_a_batch_equals_that_of_each_scenario() -> None:
    density = torch.rand(
        3, 2, 4, 7, dtype=torch.float64, generator=torch.Generator().manual_seed(0)
    )

    batched = result_of(density).relative_boundary_density()
    looped = torch.stack(
        [result_of(item).relative_boundary_density() for item in density]
    )

    assert batched.shape == (3, 2, 4, 2)
    torch.testing.assert_close(batched, looped, rtol=0.0, atol=0.0)


def test_relative_boundary_density_of_a_time_point_equals_the_stationary_one() -> None:
    # The same routine serves `ErgodicResult`, whose density has no time
    # dimension.
    density = torch.rand(
        2, 4, 7, dtype=torch.float64, generator=torch.Generator().manual_seed(1)
    )
    zeros = torch.zeros(2, 7, dtype=torch.float64)

    ratios = result_of(density).relative_boundary_density()

    for index in range(4):
        stationary = ErgodicResult(
            value=zeros,
            density=density[:, index],
            order_rate=zeros,
            ergodic_constant=zeros[:, 0],
            status=ConvergenceStatus.start(zeros[0, 0], tol=1e-8),
        )
        assert torch.equal(ratios[:, index], stationary.relative_boundary_density())


def test_relative_boundary_density_is_differentiable() -> None:
    density = torch.rand(
        1, 3, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(2)
    ).add_(0.5)
    density.requires_grad_()

    def ratios(density: torch.Tensor) -> torch.Tensor:
        return result_of(density).relative_boundary_density()

    assert torch.autograd.gradcheck(ratios, (density,))
    assert torch.autograd.gradgradcheck(ratios, (density,))


def test_relative_boundary_density_reads_nothing_on_the_host(
    host_sync_counter: HostSyncCounter,
) -> None:
    result = result_of(torch.ones(2, 3, 4, 5, dtype=torch.float64))

    with host_sync_counter() as syncs:
        result.relative_boundary_density()

    assert syncs == []
