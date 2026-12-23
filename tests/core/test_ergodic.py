"""Tests for `meanflux.core.ergodic`."""

import dataclasses
import math
from collections.abc import Callable

import pytest
import torch
from torch import nn

from meanflux import (
    ErgodicProblem,
    ErgodicResult,
    FiniteHorizonProblem,
    Grid,
    LinearQuadraticHamiltonian,
    LocalCouplingCost,
    MeanTargetCouplingCost,
    OrderRateHamiltonian,
    SupplyNetwork,
    TimeGrid,
)
from meanflux.core import ConvergenceStatus, Hamiltonian
from tests.fixture_types import HostSyncCounter

GRID = Grid(lower=-10.0, upper=30.0, size=81)


def hamiltonian(
    *, dtype: torch.dtype = torch.float64, device: torch.device | str = "cpu"
) -> Hamiltonian:
    return OrderRateHamiltonian(1.0, 0.1, 1.0, dtype=dtype, device=device)


def problem(**overrides: object) -> ErgodicProblem:
    """Build a valid problem in float64 on the CPU, with some arguments replaced."""
    arguments: dict[str, object] = {
        "hamiltonian": hamiltonian(),
        "grid": GRID,
        "demand": 2.0,
        "volatility": 0.5,
    }
    arguments.update(overrides)
    return ErgodicProblem(**arguments)  # type: ignore[arg-type]


def test_holds_the_hamiltonian_as_a_submodule_and_the_grid_as_an_attribute() -> None:
    built = problem()

    assert dict(built.named_children()) == {"hamiltonian": built.hamiltonian}
    assert built.grid is GRID
    assert "grid=Grid(lower=-10.0, upper=30.0, size=81)" in repr(built)
    assert not hasattr(built, "time_grid")


def test_coupling_cost_defaults_to_none() -> None:
    assert problem().coupling_cost is None


def test_holds_the_coupling_cost_as_a_submodule() -> None:
    coupling_cost = LocalCouplingCost(2.0, dtype=torch.float64)

    built = problem(coupling_cost=coupling_cost)

    assert dict(built.named_children()) == {
        "hamiltonian": built.hamiltonian,
        "coupling_cost": coupling_cost,
    }
    assert sorted(name for name, _ in built.named_buffers()) == [
        "coupling_cost.congestion_cost",
        "demand",
        "fill_factor",
        "hamiltonian.backlog_cost",
        "hamiltonian.holding_cost",
        "hamiltonian.ordering_cost",
        "population_weight",
        "volatility",
    ]


def test_to_moves_every_tensor_with_the_problem() -> None:
    built = problem(coupling_cost=LocalCouplingCost(2.0, dtype=torch.float64)).to(
        torch.float32
    )

    assert built.coupling_cost is not None
    assert built.coupling_cost.congestion_cost.dtype == torch.float32
    assert built.hamiltonian.ordering_cost.dtype == torch.float32
    assert built.demand.dtype == torch.float32


def test_python_numbers_take_the_dtype_and_device_of_the_hamiltonian(
    device: torch.device, dtype: torch.dtype
) -> None:
    built = problem(hamiltonian=hamiltonian(dtype=dtype, device=device))

    for name in ("demand", "volatility", "fill_factor", "population_weight"):
        tensor = getattr(built, name)
        assert tensor.dtype == dtype, name
        assert tensor.device.type == device.type, name
    assert built.demand.item() == 2.0
    assert built.volatility.item() == 0.5


def test_fill_factor_and_population_weight_default_to_one() -> None:
    built = problem()

    assert built.fill_factor.item() == 1.0
    assert built.population_weight.item() == 1.0


def test_tensors_are_registered_as_given() -> None:
    demand = torch.tensor([2.0], dtype=torch.float64)
    volatility = torch.tensor([0.5], dtype=torch.float64)

    fill_factor = torch.tensor([0.9], dtype=torch.float64)
    population_weight = torch.tensor([2.0], dtype=torch.float64)

    built = problem(
        demand=demand,
        volatility=volatility,
        fill_factor=fill_factor,
        population_weight=population_weight,
    )

    assert built.demand is demand
    assert built.volatility is volatility
    assert built.fill_factor is fill_factor
    assert built.population_weight is population_weight


def test_parameters_are_the_set_a_calibration_optimises() -> None:
    demand = nn.Parameter(torch.tensor([2.0], dtype=torch.float64))
    backlog_cost = nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
    built = problem(
        demand=demand,
        hamiltonian=OrderRateHamiltonian(1.0, 0.1, backlog_cost, dtype=torch.float64),
    )

    assert dict(built.named_parameters()) == {
        "demand": demand,
        "hamiltonian.backlog_cost": backlog_cost,
    }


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
        "population_weight",
        "volatility",
    ]
    assert target.volatility.item() == 0.7


def test_holds_the_node_data_of_the_finite_horizon_problem() -> None:
    finite = FiniteHorizonProblem(
        hamiltonian=hamiltonian(),
        grid=GRID,
        time_grid=TimeGrid(horizon=1.0, steps=4),
        demand=2.0,
        volatility=0.5,
        initial_density=torch.full((GRID.size,), 1.0 / 40.0, dtype=torch.float64),
    )

    ergodic_names = set(problem().state_dict())
    finite_names = set(finite.state_dict())

    assert finite_names - ergodic_names == {"initial_density", "terminal_cost"}
    assert ergodic_names <= finite_names


def test_batch_shape_is_empty_for_one_scenario() -> None:
    assert problem().batch_shape == torch.Size([])


def test_batch_shape_broadcasts_every_tensor() -> None:
    built = problem(
        hamiltonian=OrderRateHamiltonian(
            torch.ones(2, 1, dtype=torch.float64), 0.1, 1.0, dtype=torch.float64
        ),
        volatility=torch.full((3, 1, 1), 0.5, dtype=torch.float64),
        coupling_cost=LocalCouplingCost(
            torch.ones(1, 1, dtype=torch.float64), dtype=torch.float64
        ),
    )

    assert built.batch_shape == torch.Size([3, 2])


def test_scenario_tensors_flatten_the_batch_of_every_batched_tensor() -> None:
    ordering_cost = torch.tensor([[1.0], [2.0]], dtype=torch.float64)
    congestion_cost = torch.arange(1.0, 4.0, dtype=torch.float64).reshape(3, 1, 1)
    built = problem(
        hamiltonian=OrderRateHamiltonian(ordering_cost, 0.1, 1.0, dtype=torch.float64),
        coupling_cost=LocalCouplingCost(congestion_cost),
    )

    tensors = built._scenario_tensors()

    assert sorted(tensors) == [
        "coupling_cost.congestion_cost",
        "hamiltonian.ordering_cost",
    ]
    assert torch.equal(tensors["hamiltonian.ordering_cost"], ordering_cost.repeat(3, 1))
    assert torch.equal(
        tensors["coupling_cost.congestion_cost"],
        congestion_cost.expand(3, 2, 1).reshape(6, 1),
    )


def test_works_with_the_linear_quadratic_hamiltonian_and_the_mean_target() -> None:
    built = problem(
        hamiltonian=LinearQuadraticHamiltonian(1.0, 0.5, 5.0, dtype=torch.float64),
        coupling_cost=MeanTargetCouplingCost(2.0, -0.5, dtype=torch.float64),
    )

    assert built.batch_shape == torch.Size([])


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("hamiltonian", nn.Identity(), "hamiltonian to be a Hamiltonian"),
        ("grid", 3, "grid to be a Grid"),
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


# Nodes and the network.


def test_the_number_of_nodes_is_one_for_scalars() -> None:
    assert problem().num_nodes == 1


@pytest.mark.parametrize(
    ("name", "make"),
    [
        ("demand", lambda: torch.ones(3, dtype=torch.float64)),
        ("volatility", lambda: torch.ones(2, 3, dtype=torch.float64)),
        ("fill_factor", lambda: torch.ones(3, dtype=torch.float64)),
        ("population_weight", lambda: torch.ones(3, dtype=torch.float64)),
        (
            "hamiltonian",
            lambda: OrderRateHamiltonian(
                torch.ones(3, dtype=torch.float64), 0.1, 1.0, dtype=torch.float64
            ),
        ),
        (
            "coupling_cost",
            lambda: LocalCouplingCost(torch.ones(3, dtype=torch.float64)),
        ),
    ],
)
def test_the_number_of_nodes_follows_the_coefficients(
    name: str, make: Callable[[], object]
) -> None:
    built = problem(**{name: make()})

    assert built.num_nodes == 3
    assert built.batch_shape == torch.Size([2] if name == "volatility" else [])


@pytest.mark.parametrize(
    ("name", "make"),
    [
        ("volatility", lambda: torch.ones(2, dtype=torch.float64)),
        ("fill_factor", lambda: torch.ones(4, 1, dtype=torch.float64)),
        ("population_weight", lambda: torch.ones(2, dtype=torch.float64)),
        (
            "hamiltonian.ordering_cost",
            lambda: OrderRateHamiltonian(
                torch.ones(2, dtype=torch.float64), 0.1, 1.0, dtype=torch.float64
            ),
        ),
        (
            "coupling_cost.congestion_cost",
            lambda: LocalCouplingCost(torch.ones(2, dtype=torch.float64)),
        ),
    ],
)
def test_rejects_coefficients_of_another_number_of_nodes(
    name: str, make: Callable[[], object]
) -> None:
    argument = name.split(".")[0]
    with pytest.raises(ValueError, match=rf"{name} of shape \(\*batch, 3\)"):
        problem(**{"demand": torch.ones(3, dtype=torch.float64), argument: make()})


def test_holds_the_network_as_a_submodule_and_takes_its_number_of_nodes() -> None:
    network = SupplyNetwork([None, 0, 0])

    built = problem(network=network)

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


def test_rejects_a_network_of_another_size_than_the_coefficients() -> None:
    with pytest.raises(ValueError, match=r"demand of shape \(\*batch, 3\)"):
        problem(
            network=SupplyNetwork([None, 0, 0]),
            demand=torch.ones(2, dtype=torch.float64),
        )


def test_rejects_a_network_of_the_wrong_type() -> None:
    with pytest.raises(TypeError, match="network to be a SupplyNetwork or None"):
        problem(network=[None, 0])


@pytest.mark.gpu
def test_rejects_a_network_on_another_device() -> None:
    with pytest.raises(ValueError, match="Expected the network on cpu"):
        problem(network=SupplyNetwork([None, 0], device="cuda"))


def test_rationing_defaults_to_true_and_shows_with_a_network() -> None:
    alone = problem()
    networked = problem(network=SupplyNetwork([None, 0]), rationing=False)

    assert alone.rationing is True
    assert "rationing" not in repr(alone)
    assert networked.rationing is False
    assert "rationing=False" in repr(networked)


def test_rejects_a_rationing_flag_that_is_not_a_bool() -> None:
    with pytest.raises(TypeError, match="rationing to be a bool"):
        problem(rationing=1)


def three_nodes(**overrides: object) -> ErgodicProblem:
    """Return a problem of three nodes with every kind of tensor."""
    arguments: dict[str, object] = {
        "hamiltonian": OrderRateHamiltonian(
            torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64),
            0.1,
            torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float64),
            dtype=torch.float64,
        ),
        "demand": torch.arange(3.0, dtype=torch.float64),
        "fill_factor": torch.tensor([0.5, 0.75, 1.0], dtype=torch.float64),
        "network": SupplyNetwork([None, 0, 0]),
        "population_weight": torch.tensor([1.0, 0.5, 2.0], dtype=torch.float64),
    }
    arguments.update(overrides)
    return problem(**arguments)


def test_node_tensors_select_the_node_dimension_of_every_coefficient() -> None:
    built = three_nodes()
    index = torch.tensor([2, 0])

    tensors = built._node_tensors(index)

    # Scalars broadcast over any selection.
    assert sorted(tensors) == [
        "demand",
        "fill_factor",
        "hamiltonian.backlog_cost",
        "hamiltonian.ordering_cost",
        "population_weight",
    ]
    assert torch.equal(tensors["demand"], torch.tensor([2.0, 0.0]).double())
    assert torch.equal(tensors["fill_factor"], torch.tensor([1.0, 0.5]).double())
    assert torch.equal(
        tensors["hamiltonian.backlog_cost"],
        built.get_buffer("hamiltonian.backlog_cost")[:, [2, 0]],
    )
    assert torch.equal(tensors["population_weight"], torch.tensor([2.0, 1.0]).double())


def test_independent_nodes_share_every_tensor_without_the_network() -> None:
    built = three_nodes()

    nodes = built._independent_nodes()

    assert nodes.network is None
    assert nodes.num_nodes == 3
    assert nodes.hamiltonian is built.hamiltonian
    assert nodes.coupling_cost is built.coupling_cost
    for name in ("demand", "volatility", "fill_factor", "population_weight"):
        assert getattr(nodes, name) is getattr(built, name), name


def test_independent_nodes_keep_the_nodes_of_a_network_of_scalars() -> None:
    built = problem(network=SupplyNetwork([None, 0, 1]))

    nodes = built._independent_nodes()

    assert nodes.num_nodes == 3
    assert nodes.demand.shape == (3,)
    assert nodes.demand.data_ptr() == built.demand.data_ptr()


def test_rejects_batch_shapes_that_do_not_broadcast() -> None:
    with pytest.raises(ValueError, match="do not broadcast"):
        problem(
            demand=torch.full((2, 1), 2.0, dtype=torch.float64),
            volatility=torch.full((3, 1), 0.5, dtype=torch.float64),
        )


def test_rejects_tensors_of_another_dtype() -> None:
    with pytest.raises(TypeError, match="one dtype"):
        problem(volatility=torch.tensor([0.5], dtype=torch.float32))
    with pytest.raises(TypeError, match="one dtype"):
        problem(coupling_cost=LocalCouplingCost(2.0, dtype=torch.float32))


@pytest.mark.gpu
def test_rejects_tensors_on_two_devices() -> None:
    with pytest.raises(ValueError, match="one device"):
        problem(volatility=torch.tensor([0.5], dtype=torch.float64, device="cuda"))


def test_checks_no_value_without_validate(host_sync_counter: HostSyncCounter) -> None:
    with host_sync_counter() as syncs:
        problem(demand=torch.tensor([-1.0]).double(), volatility=0.0)

    assert syncs == []


def test_validation_reads_the_device_once_per_check(
    host_sync_counter: HostSyncCounter,
) -> None:
    with host_sync_counter() as syncs:
        problem(validate=True)

    assert syncs == ["__bool__"] * 4


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"demand": -1.0}, "demand to be finite and nonnegative"),
        ({"volatility": 0.0}, "volatility to be finite and positive"),
        ({"volatility": -0.5}, "volatility to be finite and positive"),
        (
            {"demand": torch.tensor([math.nan], dtype=torch.float64)},
            "demand to be finite and nonnegative",
        ),
        ({"fill_factor": 1.5}, r"fill_factor to be in \[0, 1\]"),
        ({"fill_factor": -0.1}, r"fill_factor to be in \[0, 1\]"),
        ({"population_weight": 0.0}, "population_weight to be finite and positive"),
    ],
    ids=[
        "negative-demand",
        "zero-volatility",
        "negative-volatility",
        "nan-demand",
        "fill-factor-above-one",
        "negative-fill-factor",
        "zero-population-weight",
    ],
)
def test_validation_rejects_values_out_of_range(
    overrides: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        problem(validate=True, **overrides)


def test_validation_accepts_the_extremes_of_every_range() -> None:
    problem(validate=True, demand=0.0, volatility=1e-12, fill_factor=0.0)
    problem(validate=True, fill_factor=1.0, population_weight=1e-12)


# The guess of the density.


def guess(*batch: int, nodes: int = 1) -> torch.Tensor:
    """Return densities of mass one on `GRID`, shape `(*batch, nodes, Nx)`."""
    points = GRID.points(dtype=torch.float64)
    density = torch.exp(-0.5 * ((points - 4.0) / 2.0) ** 2)
    density = density / (GRID.spacing * density.sum())
    return density.expand(*batch, nodes, -1).clone()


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
    density = guess()

    # The guess is registered as a buffer also when it is `None`, so that
    # `torch.func.functional_call` can replace it for the duration of a call.
    seen = torch.func.functional_call(
        GuessReader(built), {"held.density_guess": density}, ()
    )

    assert seen is density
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
    density = guess()
    parameter = nn.Parameter(guess())

    assert problem(density_guess=density).density_guess is density
    assert "density_guess" in problem(density_guess=density).state_dict()
    assert dict(problem(density_guess=parameter).named_parameters()) == {
        "density_guess": parameter
    }


def test_to_moves_the_density_guess_with_the_problem() -> None:
    built = problem(density_guess=guess()).to(torch.float32)

    assert built.density_guess is not None
    assert built.density_guess.dtype == torch.float32


def test_density_guess_may_be_shared_by_every_node_and_scenario() -> None:
    built = three_nodes(density_guess=guess()[0])

    # A function on the grid alone broadcasts against any selection.
    assert built.batch_shape == (2,)
    assert "density_guess" not in built._node_tensors(torch.tensor([2, 0]))
    assert "density_guess" not in built._scenario_tensors()


def test_batch_shape_and_scenario_tensors_include_the_density_guess() -> None:
    density = guess(4)
    built = problem(density_guess=density)

    assert built.batch_shape == (4,)
    assert built._scenario_tensors()["density_guess"].data_ptr() == density.data_ptr()


def test_node_tensors_select_the_nodes_of_the_density_guess() -> None:
    density = guess(nodes=3) * torch.tensor([1.0, 2.0, 3.0]).double().unsqueeze(-1)
    built = three_nodes(density_guess=density)

    tensors = built._node_tensors(torch.tensor([2, 0]))

    assert torch.equal(tensors["density_guess"], density[[2, 0]])
    assert built._independent_nodes().density_guess is density


def test_rejects_a_density_guess_that_is_not_a_tensor() -> None:
    with pytest.raises(TypeError, match="density_guess to be a Tensor or None"):
        problem(density_guess=0.5)


@pytest.mark.parametrize(
    "shape",
    [(), (GRID.size + 1,), (2, GRID.size)],
    ids=["scalar", "grid", "nodes"],
)
def test_rejects_a_density_guess_that_does_not_live_on_the_grid(
    shape: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError, match="density_guess of shape"):
        problem(density_guess=torch.zeros(shape, dtype=torch.float64))


def test_rejects_a_density_guess_of_another_dtype() -> None:
    with pytest.raises(TypeError, match="one dtype"):
        problem(density_guess=guess().float())


def test_validation_checks_the_density_guess_with_two_reads(
    host_sync_counter: HostSyncCounter,
) -> None:
    with host_sync_counter() as cold:
        problem(validate=True)
    with host_sync_counter() as warm:
        problem(density_guess=guess(), validate=True)
    with host_sync_counter() as unchecked:
        problem(density_guess=-guess())

    assert warm == [*cold, "__bool__", "__bool__"]
    assert unchecked == []


def test_validation_rejects_a_density_guess_that_is_no_density() -> None:
    negative, undefined = guess(), guess()
    negative[0, 7] = -1e-3
    undefined[0, 0] = math.nan

    with pytest.raises(ValueError, match="density_guess to be finite and nonnegative"):
        problem(density_guess=negative, validate=True)
    with pytest.raises(ValueError, match="density_guess of mass 1"):
        problem(density_guess=1.01 * guess(), validate=True)
    with pytest.raises(ValueError, match="density_guess to be finite and nonnegative"):
        problem(density_guess=undefined, validate=True)


def test_result_is_a_frozen_record() -> None:
    function = torch.zeros(1, GRID.size)
    status = ConvergenceStatus.start(torch.tensor(0.0), tol=1e-8)
    result = ErgodicResult(
        value=function,
        density=function,
        order_rate=function,
        ergodic_constant=torch.zeros(1),
        status=status,
    )

    with pytest.raises(dataclasses.FrozenInstanceError):
        result.ergodic_constant = torch.ones(1)  # type: ignore[misc]
    assert [field.name for field in dataclasses.fields(result)] == [
        "value",
        "density",
        "order_rate",
        "ergodic_constant",
        "status",
    ]


def result_of(density: torch.Tensor) -> ErgodicResult:
    """Return a result record that holds `density`, shape `(*batch, V, Nx)`."""
    zeros = torch.zeros_like(density)
    residual = zeros[..., 0, 0]
    return ErgodicResult(
        value=zeros,
        density=density,
        order_rate=zeros,
        ergodic_constant=zeros[..., 0],
        status=ConvergenceStatus.start(residual, tol=1e-8),
    )


def test_relative_boundary_density_divides_both_ends_by_the_peak(
    device: torch.device, dtype: torch.dtype
) -> None:
    density = torch.tensor(
        [
            [[1.0, 2.0, 4.0, 2.0, 0.5], [0.0, 1.0, 3.0, 3.0, 3.0]],
            [[2.0, 2.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0]],
        ],
        dtype=dtype,
        device=device,
    )

    ratios = result_of(density).relative_boundary_density()

    # Powers of two, so every ratio is exact in every dtype.
    expected = torch.tensor(
        [[[0.25, 0.125], [0.0, 1.0]], [[1.0, 0.5], [1.0, 1.0]]],
        dtype=dtype,
        device=device,
    )
    torch.testing.assert_close(ratios, expected, rtol=0.0, atol=0.0)


def test_relative_boundary_density_of_a_batch_equals_that_of_each_scenario() -> None:
    density = torch.rand(
        3, 2, 7, dtype=torch.float64, generator=torch.Generator().manual_seed(0)
    )

    batched = result_of(density).relative_boundary_density()
    looped = torch.stack(
        [result_of(item).relative_boundary_density() for item in density]
    )

    torch.testing.assert_close(batched, looped, rtol=0.0, atol=0.0)


def test_relative_boundary_density_reads_nothing_on_the_host(
    host_sync_counter: HostSyncCounter,
) -> None:
    result = result_of(torch.ones(2, 3, 5, dtype=torch.float64))

    with host_sync_counter() as syncs:
        result.relative_boundary_density()

    assert syncs == []
