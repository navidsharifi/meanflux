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
        "hamiltonian.backlog_cost",
        "hamiltonian.holding_cost",
        "hamiltonian.ordering_cost",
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

    for name in ("demand", "volatility"):
        tensor = getattr(built, name)
        assert tensor.dtype == dtype, name
        assert tensor.device.type == device.type, name
    assert built.demand.item() == 2.0
    assert built.volatility.item() == 0.5


def test_tensors_are_registered_as_given() -> None:
    demand = torch.tensor([2.0], dtype=torch.float64)
    volatility = torch.tensor([0.5], dtype=torch.float64)

    built = problem(demand=demand, volatility=volatility)

    assert built.demand is demand
    assert built.volatility is volatility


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
        "hamiltonian.backlog_cost",
        "hamiltonian.holding_cost",
        "hamiltonian.ordering_cost",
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

    assert finite_names - ergodic_names == {
        "fill_factor",
        "initial_density",
        "population_weight",
        "terminal_cost",
    }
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


@pytest.mark.parametrize(
    ("name", "make"),
    [
        ("demand", lambda: torch.ones(3, dtype=torch.float64)),
        ("volatility", lambda: torch.ones(2, 3, dtype=torch.float64)),
        (
            "coupling_cost.congestion_cost",
            lambda: LocalCouplingCost(torch.ones(2, dtype=torch.float64)),
        ),
    ],
)
def test_rejects_more_than_one_node(name: str, make: Callable[[], object]) -> None:
    argument = name.split(".")[0]
    with pytest.raises(ValueError, match=rf"{name} of shape \(\*batch, 1\)"):
        problem(**{argument: make()})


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

    assert syncs == ["__bool__"] * 2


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
    ],
    ids=["negative-demand", "zero-volatility", "negative-volatility", "nan-demand"],
)
def test_validation_rejects_values_out_of_range(
    overrides: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        problem(validate=True, **overrides)


def test_validation_accepts_the_extremes_of_every_range() -> None:
    problem(validate=True, demand=0.0, volatility=1e-12)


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
