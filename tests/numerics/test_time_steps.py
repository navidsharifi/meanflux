"""Tests for `meanflux.numerics.time_steps`.

The references assemble the scheme without the routines of the package:
one-sided differences by `torch.diff`, the generator entry by entry
(`upwind_matrix`), and dense solves. The numerical Hamiltonian and its
drifts come from `Hamiltonian`, which `tests/core/test_hamiltonian_base.py`
checks against independent oracles.
"""

import math
from collections.abc import Callable
from typing import Any

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from torch.autograd import gradcheck, gradgradcheck

from meanflux import Grid, LinearQuadraticHamiltonian, OrderRateHamiltonian
from meanflux.core import Hamiltonian
from meanflux.numerics import fokker_planck_step, hjb_step, midpoint
from tests.fixture_types import HostSyncCounter, OperationCounter
from tests.oracles import gaussian_density, upwind_matrix
from tests.tolerances import rounding_tolerance
from tools.cuda_graphs import as_if_captured, capture

GRID = Grid(lower=-5.0, upper=15.0, size=81)
STEP = 0.05
NODES = 3


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["order_rate", "linear_quadratic"])
def test_captured_steps_replay_the_eager_steps_on_new_inputs(kind: str) -> None:
    hamiltonian = FACTORIES[kind](torch.float64, "cuda")
    value_next, density = terminal_values(device="cuda"), densities(device="cuda")
    demand, diffusion = node_inputs(device="cuda")
    cost = hamiltonian.running_cost(GRID)
    options: dict[str, Any] = {
        "hamiltonian": hamiltonian,
        "demand": demand,
        "diffusion": diffusion,
        "step_size": STEP,
        "spacing": GRID.spacing,
    }

    def both() -> tuple[torch.Tensor, torch.Tensor]:
        value = hjb_step(value_next, cost, **options)
        return value, fokker_planck_step(density, value, **options)

    graph, (value, density_next) = capture(both)
    value_next.mul_(1.5)
    density.copy_(density.flip(-1))
    graph.replay()
    torch.cuda.synchronize()

    with as_if_captured():
        expected_value, expected_density = both()
    assert torch.equal(value, expected_value)
    assert torch.equal(density_next, expected_density)


# Tensor operations of the steps on 3 nodes of 81 points, pinned (see
# `test_operation_counts_are_fixed_by_the_number_of_iterations`).
HJB_ITERATION = 131
FOKKER_PLANCK = 109


def order_rate(
    dtype: torch.dtype = torch.float64, device: torch.device | str = "cpu"
) -> Hamiltonian:
    return OrderRateHamiltonian(
        torch.tensor([1.0, 2.0, 0.5], dtype=dtype, device=device),
        torch.tensor([0.1, 0.3, 0.2], dtype=dtype, device=device),
        torch.tensor([1.0, 2.0, 4.0], dtype=dtype, device=device),
    )


def linear_quadratic(
    dtype: torch.dtype = torch.float64, device: torch.device | str = "cpu"
) -> Hamiltonian:
    return LinearQuadraticHamiltonian(
        torch.tensor([1.0, 2.0, 0.5], dtype=dtype, device=device),
        torch.tensor([0.5, 1.0, 2.0], dtype=dtype, device=device),
        torch.tensor([5.0, 3.0, 8.0], dtype=dtype, device=device),
    )


FACTORIES: dict[str, Callable[..., Hamiltonian]] = {
    "order_rate": order_rate,
    "linear_quadratic": linear_quadratic,
}


@pytest.fixture(params=sorted(FACTORIES))
def kind(request: pytest.FixtureRequest) -> str:
    name: str = request.param
    return name


def node_inputs(
    dtype: torch.dtype = torch.float64, device: torch.device | str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the demand and the diffusion of the three nodes."""
    demand = torch.tensor([2.0, 0.5, 1.0], dtype=dtype, device=device)
    diffusion = torch.tensor([0.125, 0.5, 0.02], dtype=dtype, device=device)
    return demand, diffusion


def terminal_values(
    dtype: torch.dtype = torch.float64, device: torch.device | str = "cpu"
) -> torch.Tensor:
    """Return a smooth value function per node, shape `(3, n)`."""
    points = GRID.points(dtype=torch.float64)
    centres = torch.tensor([[3.0], [6.0], [0.0]], dtype=torch.float64)
    values = 0.05 * (points - centres) ** 2 + 0.3 * torch.sin(points)
    return values.to(dtype=dtype, device=device)


def densities(
    dtype: torch.dtype = torch.float64, device: torch.device | str = "cpu"
) -> torch.Tensor:
    """Return a Gaussian density per node, of mass one, shape `(3, n)`."""
    points = GRID.points(dtype=torch.float64)
    rows = [
        gaussian_density(points, GRID.spacing, mean=mean, deviation=deviation)
        for mean, deviation in ((2.0, 1.0), (8.0, 2.0), (-1.0, 0.5))
    ]
    return torch.stack(rows).to(dtype=dtype, device=device)


def differences(values: torch.Tensor, spacing: float) -> tuple[torch.Tensor, ...]:
    """Return D+ u and D- u with zero differences across the ends."""
    steps = torch.diff(values, dim=-1) / spacing
    zero = torch.zeros_like(values[..., :1])
    return torch.cat([steps, zero], dim=-1), torch.cat([zero, steps], dim=-1)


def dense_generator(
    hamiltonian: Hamiltonian,
    value: torch.Tensor,
    demand: torch.Tensor,
    diffusion: torch.Tensor,
) -> torch.Tensor:
    """Assemble the dense generator of the optimal drifts at `value` per node."""
    forward, backward = differences(value, GRID.spacing)
    upward, downward = hamiltonian.upwind_drifts(forward, backward, demand)
    return torch.stack(
        [
            upwind_matrix(
                upward[node],
                downward[node],
                diffusion[node].expand(GRID.size),
                GRID.spacing,
            )
            for node in range(NODES)
        ]
    )


def hjb_residual(
    hamiltonian: Hamiltonian,
    value: torch.Tensor,
    value_next: torch.Tensor,
    demand: torch.Tensor,
    diffusion: torch.Tensor,
) -> torch.Tensor:
    r"""Return $\Delta t$ times the residual of the implicit HJB equation, densely."""
    forward, backward = differences(value, GRID.spacing)
    numerical = hamiltonian.numerical_hamiltonian(forward, backward, demand)
    still = torch.zeros(GRID.size, dtype=torch.float64)
    laplacian = torch.stack(
        [
            upwind_matrix(still, still, diffusion[node].expand(GRID.size), GRID.spacing)
            for node in range(NODES)
        ]
    )
    second = (laplacian @ value.unsqueeze(-1)).squeeze(-1)
    cost = hamiltonian.running_cost(GRID)
    return value - value_next + STEP * (-second + numerical - cost)


def step_backward(
    hamiltonian: Hamiltonian,
    value_next: torch.Tensor,
    *,
    newton_iterations: int = 8,
    demand: torch.Tensor | None = None,
    diffusion: torch.Tensor | None = None,
) -> torch.Tensor:
    default_demand, default_diffusion = node_inputs(value_next.dtype, value_next.device)
    return hjb_step(
        value_next,
        hamiltonian.running_cost(GRID),
        hamiltonian=hamiltonian,
        demand=default_demand if demand is None else demand,
        diffusion=default_diffusion if diffusion is None else diffusion,
        step_size=STEP,
        spacing=GRID.spacing,
        newton_iterations=newton_iterations,
    )


def step_forward(
    hamiltonian: Hamiltonian,
    density: torch.Tensor,
    value: torch.Tensor,
    *,
    step_size: float = STEP,
) -> torch.Tensor:
    demand, diffusion = node_inputs(density.dtype, density.device)
    return fokker_planck_step(
        density,
        value,
        hamiltonian=hamiltonian,
        demand=demand,
        diffusion=diffusion,
        step_size=step_size,
        spacing=GRID.spacing,
    )


# The HJB step.


def test_hjb_step_solves_the_implicit_equation(
    kind: str, device: torch.device, dtype: torch.dtype
) -> None:
    hamiltonian = FACTORIES[kind](dtype, device)
    value_next = terminal_values(dtype, device)

    value = step_backward(hamiltonian, value_next)

    assert value.dtype == dtype
    assert value.device.type == device.type
    residual = hjb_residual(
        FACTORIES[kind](),
        value.double().cpu(),
        value_next.double().cpu(),
        *node_inputs(),
    )
    scale = float(value_next.abs().max())
    assert float(residual.abs().max()) <= rounding_tolerance(dtype) * scale


def test_one_newton_iteration_solves_the_step_linearised_at_the_later_value(
    kind: str,
) -> None:
    hamiltonian = FACTORIES[kind]()
    value_next = terminal_values()
    demand, diffusion = node_inputs()

    value = step_backward(hamiltonian, value_next, newton_iterations=1)

    forward, backward = differences(value_next, GRID.spacing)
    upward, downward = hamiltonian.upwind_drifts(forward, backward, demand)
    numerical = hamiltonian.numerical_hamiltonian(forward, backward, demand)
    linearised = numerical + upward * forward - downward * backward
    rhs = value_next + STEP * (hamiltonian.running_cost(GRID) - linearised)
    matrix = torch.eye(GRID.size, dtype=torch.float64) - STEP * dense_generator(
        hamiltonian, value_next, demand, diffusion
    )
    expected = torch.linalg.solve(matrix, rhs.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(
        value, expected, rtol=0.0, atol=rounding_tolerance(torch.float64)
    )


@pytest.mark.parametrize(
    ("kind_name", "step_size", "iterations"),
    [
        ("order_rate", 0.01, 3),
        ("order_rate", 0.1, 4),
        ("linear_quadratic", 0.01, 3),
        ("linear_quadratic", 0.1, 4),
    ],
)
def test_newton_reaches_rounding_in_the_documented_number_of_iterations(
    kind_name: str, step_size: float, iterations: int
) -> None:
    grid = Grid(lower=-10.0, upper=30.0, size=401)
    hamiltonian = (
        OrderRateHamiltonian(1.0, 0.1, 1.0, dtype=torch.float64)
        if kind_name == "order_rate"
        else LinearQuadraticHamiltonian(1.0, 0.5, 5.0, dtype=torch.float64)
    )
    demand = torch.tensor([2.0], dtype=torch.float64)
    diffusion = torch.tensor([0.125], dtype=torch.float64)
    cost = hamiltonian.running_cost(grid)

    def step(value_next: torch.Tensor, newton_iterations: int) -> torch.Tensor:
        return hjb_step(
            value_next,
            cost,
            hamiltonian=hamiltonian,
            demand=demand,
            diffusion=diffusion,
            step_size=step_size,
            spacing=grid.spacing,
            newton_iterations=newton_iterations,
        )

    value_next = torch.zeros(1, grid.size, dtype=torch.float64)
    errors = []
    for _ in range(5):
        value = step(value_next, iterations)
        errors.append(float((value - step(value_next, 12)).abs().max()))
        value_next = value

    scale = float(value_next.abs().max())
    assert max(errors) <= rounding_tolerance(torch.float64) * scale


def test_newton_converges_faster_than_linearly(kind: str) -> None:
    hamiltonian = FACTORIES[kind]()
    value_next = terminal_values()
    exact = step_backward(hamiltonian, value_next, newton_iterations=12)

    errors = [
        float(
            (step_backward(hamiltonian, value_next, newton_iterations=k) - exact)
            .abs()
            .max()
        )
        for k in (1, 2, 3)
    ]

    assert errors[1] <= 0.1 * errors[0]
    assert errors[2] <= 0.1 * errors[1] or errors[2] <= 1e-13


def test_hjb_step_commutes_with_adding_a_constant(kind: str) -> None:
    hamiltonian = FACTORIES[kind]()
    value_next = terminal_values()

    shifted = step_backward(hamiltonian, value_next + 2.5)

    torch.testing.assert_close(
        shifted,
        step_backward(hamiltonian, value_next) + 2.5,
        rtol=0.0,
        atol=rounding_tolerance(torch.float64),
    )


@given(seed=st.integers(0, 2**31 - 1), gap=st.floats(0.0, 3.0))
def test_hjb_step_is_monotone(seed: int, gap: float) -> None:
    hamiltonian = order_rate()
    generator = torch.Generator().manual_seed(seed)
    value_next = terminal_values()
    raised = value_next + gap * torch.rand(
        value_next.shape, generator=generator, dtype=torch.float64
    )

    lower = step_backward(hamiltonian, value_next)
    upper = step_backward(hamiltonian, raised)

    assert float((lower - upper).max()) <= rounding_tolerance(torch.float64) * 10.0


def test_a_step_without_cost_keeps_a_constant_value(kind: str) -> None:
    hamiltonian = FACTORIES[kind]()
    value_next = torch.full((NODES, GRID.size), 1.5, dtype=torch.float64)
    demand, diffusion = node_inputs()

    value = hjb_step(
        value_next,
        torch.zeros_like(value_next),
        hamiltonian=hamiltonian,
        demand=demand,
        diffusion=diffusion,
        step_size=STEP,
        spacing=GRID.spacing,
    )

    # g(0, 0) = H_0(0) = 0 for both Hamiltonians.
    torch.testing.assert_close(value, value_next, rtol=0.0, atol=1e-14)


# The Fokker-Planck step.


def test_fokker_planck_step_solves_the_transposed_system(
    kind: str, device: torch.device, dtype: torch.dtype
) -> None:
    hamiltonian = FACTORIES[kind](dtype, device)
    density, value = densities(dtype, device), terminal_values(dtype, device)

    after = step_forward(hamiltonian, density, value)

    assert after.dtype == dtype
    assert after.device.type == device.type
    reference = FACTORIES[kind]()
    matrix = torch.eye(GRID.size, dtype=torch.float64) - STEP * dense_generator(
        reference, value.double().cpu(), *node_inputs()
    )
    expected = torch.linalg.solve(
        matrix.mT, density.double().cpu().unsqueeze(-1)
    ).squeeze(-1)
    tolerance = rounding_tolerance(dtype)
    torch.testing.assert_close(after.double().cpu(), expected, rtol=0.0, atol=tolerance)


@given(
    seed=st.integers(0, 2**31 - 1),
    step_size=st.floats(1e-3, 10.0),
    bias=st.floats(-5.0, 5.0),
)
def test_fokker_planck_step_keeps_mass_and_positivity(
    seed: int, step_size: float, bias: float
) -> None:
    generator = torch.Generator().manual_seed(seed)
    density = torch.rand((NODES, GRID.size), generator=generator, dtype=torch.float64)
    density[..., ::3] = 0.0
    value = terminal_values() + bias * GRID.points(dtype=torch.float64)

    after = step_forward(order_rate(), density, value, step_size=step_size)

    mass = midpoint(density, spacing=GRID.spacing)
    torch.testing.assert_close(
        midpoint(after, spacing=GRID.spacing),
        mass,
        rtol=rounding_tolerance(torch.float64),
        atol=0.0,
    )
    assert bool((after >= 0).all())


def test_the_fokker_planck_step_is_the_adjoint_of_the_linearised_hjb_step(
    kind: str,
) -> None:
    hamiltonian = FACTORIES[kind]()
    density, value = densities(), terminal_values()
    test_function = torch.cos(GRID.points(dtype=torch.float64)).expand(NODES, -1)
    matrix = torch.eye(GRID.size, dtype=torch.float64) - STEP * dense_generator(
        hamiltonian, value, *node_inputs()
    )

    after = step_forward(hamiltonian, density, value)

    # h <m^{n+1}, (I - dt A) w> = h <m^n, w> for every grid function w.
    paired = (matrix @ test_function.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(
        midpoint(after * paired, spacing=GRID.spacing),
        midpoint(density * test_function, spacing=GRID.spacing),
        rtol=0.0,
        atol=rounding_tolerance(torch.float64),
    )


def test_a_step_without_drift_or_diffusion_keeps_the_density() -> None:
    hamiltonian = order_rate()
    density = densities()

    after = fokker_planck_step(
        density,
        torch.zeros_like(density),
        hamiltonian=hamiltonian,
        demand=torch.zeros(NODES, dtype=torch.float64),
        diffusion=torch.zeros(NODES, dtype=torch.float64),
        step_size=STEP,
        spacing=GRID.spacing,
    )

    torch.testing.assert_close(after, density, rtol=0.0, atol=0.0)


# Contracts shared by both steps.


def test_batched_steps_equal_looped_steps(kind: str) -> None:
    hamiltonian = FACTORIES[kind]()
    _, diffusion = node_inputs()
    demand = torch.tensor([[2.0, 0.5, 1.0], [1.0, 1.5, 0.0]], dtype=torch.float64)
    value_next = torch.stack([terminal_values(), 1.3 * terminal_values()])
    density = torch.stack([densities(), densities().flip(-1)])

    value = step_backward(hamiltonian, value_next, demand=demand, diffusion=diffusion)
    after = fokker_planck_step(
        density,
        value,
        hamiltonian=hamiltonian,
        demand=demand,
        diffusion=diffusion,
        step_size=STEP,
        spacing=GRID.spacing,
    )

    for scenario in range(2):
        single = step_backward(
            hamiltonian, value_next[scenario], demand=demand[scenario]
        )
        torch.testing.assert_close(value[scenario], single, rtol=0.0, atol=1e-13)
        torch.testing.assert_close(
            after[scenario],
            fokker_planck_step(
                density[scenario],
                single,
                hamiltonian=hamiltonian,
                demand=demand[scenario],
                diffusion=diffusion,
                step_size=STEP,
                spacing=GRID.spacing,
            ),
            rtol=0.0,
            atol=1e-13,
        )


def test_inputs_per_node_broadcast_against_a_batch_of_grid_functions() -> None:
    hamiltonian = order_rate()
    value_next = terminal_values().expand(4, NODES, GRID.size)

    value = step_backward(hamiltonian, value_next)

    assert value.shape == (4, NODES, GRID.size)
    torch.testing.assert_close(value[2], step_backward(hamiltonian, terminal_values()))


def test_a_fill_factor_tensor_is_passed_to_the_hamiltonian() -> None:
    hamiltonian = order_rate()
    demand, diffusion = node_inputs()
    fill = torch.tensor([1.0, 0.5, 0.8], dtype=torch.float64)

    value = hjb_step(
        terminal_values(),
        hamiltonian.running_cost(GRID),
        hamiltonian=hamiltonian,
        demand=demand,
        diffusion=diffusion,
        step_size=STEP,
        spacing=GRID.spacing,
        fill_factor=fill,
    )
    full = hjb_step(
        terminal_values(),
        hamiltonian.running_cost(GRID),
        hamiltonian=hamiltonian,
        demand=demand,
        diffusion=diffusion,
        step_size=STEP,
        spacing=GRID.spacing,
        fill_factor=1.0,
    )

    torch.testing.assert_close(value[0], full[0])
    # Rationing makes orders less effective, so the value rises.
    assert bool((value[1:] >= full[1:] - 1e-12).all())
    assert not torch.equal(value[1:], full[1:])


def test_half_precision_steps_compute_in_float32(half_dtype: torch.dtype) -> None:
    hamiltonian = order_rate(torch.float32)
    cost = hamiltonian.running_cost(GRID)

    def both(dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        demand, diffusion = node_inputs(dtype)
        options = {"demand": demand, "diffusion": diffusion, "step_size": STEP}
        value = hjb_step(
            terminal_values(dtype),
            cost.to(dtype),
            hamiltonian=hamiltonian,
            spacing=GRID.spacing,
            **options,  # type: ignore[arg-type]
        )
        after = fokker_planck_step(
            densities(dtype),
            value,
            hamiltonian=hamiltonian,
            spacing=GRID.spacing,
            **options,  # type: ignore[arg-type]
        )
        return value, after

    value, after = both(half_dtype)

    assert value.dtype == half_dtype
    assert after.dtype == half_dtype
    # The inputs are rounded to half precision first, then everything runs in
    # float32, so the result is the float32 step of the rounded inputs.
    rounded = {
        name: tensor.to(half_dtype).float()
        for name, tensor in (("value", terminal_values()),)
    }
    demand, diffusion = node_inputs(half_dtype)
    reference = hjb_step(
        rounded["value"],
        cost.to(half_dtype).float(),
        hamiltonian=hamiltonian,
        demand=demand.float(),
        diffusion=diffusion.float(),
        step_size=STEP,
        spacing=GRID.spacing,
    )
    torch.testing.assert_close(value, reference.to(half_dtype), rtol=0.0, atol=0.0)


def test_steps_never_synchronise(host_sync_counter: HostSyncCounter) -> None:
    hamiltonian = order_rate()
    value_next, density = terminal_values(), densities()

    with host_sync_counter() as syncs:
        value = step_backward(hamiltonian, value_next)
        step_forward(hamiltonian, density, value)

    assert syncs == []


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype")
def test_steps_have_no_synchronising_operator_on_a_gpu() -> None:
    hamiltonian = order_rate(device="cuda")
    value_next, density = terminal_values(device="cuda"), densities(device="cuda")
    demand, diffusion = node_inputs(device="cuda")
    cost = hamiltonian.running_cost(GRID)
    options = {
        "hamiltonian": hamiltonian,
        "demand": demand,
        "diffusion": diffusion,
        "step_size": STEP,
        "spacing": GRID.spacing,
    }

    def both() -> torch.Tensor:
        value = hjb_step(value_next, cost, **options)  # type: ignore[arg-type]
        return fokker_planck_step(density, value, **options)  # type: ignore[arg-type]

    both()
    torch.cuda.synchronize()
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        both()
    finally:
        torch.cuda.set_sync_debug_mode(previous)


def test_operation_counts_are_fixed_by_the_number_of_iterations(
    operation_counter: OperationCounter,
) -> None:
    hamiltonian = order_rate()
    value_next, density = terminal_values(), densities()
    cost = hamiltonian.running_cost(GRID)
    demand, diffusion = node_inputs()
    options = {
        "hamiltonian": hamiltonian,
        "demand": demand,
        "diffusion": diffusion,
        "step_size": STEP,
        "spacing": GRID.spacing,
    }
    counts = []
    for iterations in (1, 2):
        with operation_counter() as operations:
            hjb_step(value_next, cost, newton_iterations=iterations, **options)  # type: ignore[arg-type]
        counts.append(len(operations))
    with operation_counter() as forward_operations:
        fokker_planck_step(density, value_next, **options)  # type: ignore[arg-type]

    # Shapes fix the counts. One Newton iteration is the differences, the
    # numerical Hamiltonian and its drifts in one call, the generator, the
    # right-hand side and one tridiagonal solve of 3 systems of 81 points.
    assert counts == [HJB_ITERATION, 2 * HJB_ITERATION]
    assert len(forward_operations) == FOKKER_PLANCK


def test_gradients_of_the_hjb_step_are_correct(kind: str) -> None:
    size = 7
    grid = Grid(lower=-1.0, upper=2.0, size=size)
    generator = torch.Generator().manual_seed(3)

    def inputs() -> list[torch.Tensor]:
        return [
            torch.rand(NODES, size, generator=generator, dtype=torch.float64),
            torch.rand(NODES, size, generator=generator, dtype=torch.float64),
            0.5 + torch.rand(NODES, generator=generator, dtype=torch.float64),
            0.1 + torch.rand(NODES, generator=generator, dtype=torch.float64),
            0.5 + 0.5 * torch.rand(NODES, generator=generator, dtype=torch.float64),
            0.5 + torch.rand(NODES, generator=generator, dtype=torch.float64),
        ]

    def step(
        value_next: torch.Tensor,
        cost: torch.Tensor,
        demand: torch.Tensor,
        diffusion: torch.Tensor,
        fill: torch.Tensor,
        ordering: torch.Tensor,
    ) -> torch.Tensor:
        hamiltonian = (
            OrderRateHamiltonian(ordering, 0.1, 1.0, dtype=torch.float64)
            if kind == "order_rate"
            else LinearQuadraticHamiltonian(ordering, 0.5, 1.0, dtype=torch.float64)
        )
        return hjb_step(
            value_next,
            cost,
            hamiltonian=hamiltonian,
            demand=demand,
            diffusion=diffusion,
            step_size=0.1,
            spacing=grid.spacing,
            fill_factor=fill,
            newton_iterations=2,
        )

    arguments = tuple(tensor.requires_grad_() for tensor in inputs())
    assert gradcheck(step, arguments)
    assert gradgradcheck(step, arguments)


def test_gradients_of_the_fokker_planck_step_are_correct(kind: str) -> None:
    size = 7
    grid = Grid(lower=-1.0, upper=2.0, size=size)
    generator = torch.Generator().manual_seed(4)
    hamiltonian = FACTORIES[kind]()

    def step(
        density: torch.Tensor,
        value: torch.Tensor,
        demand: torch.Tensor,
        diffusion: torch.Tensor,
        fill: torch.Tensor,
    ) -> torch.Tensor:
        return fokker_planck_step(
            density,
            value,
            hamiltonian=hamiltonian,
            demand=demand,
            diffusion=diffusion,
            step_size=0.1,
            spacing=grid.spacing,
            fill_factor=fill,
        )

    arguments = (
        torch.rand(NODES, size, generator=generator, dtype=torch.float64),
        3.0 * torch.rand(NODES, size, generator=generator, dtype=torch.float64),
        0.5 + torch.rand(NODES, generator=generator, dtype=torch.float64),
        0.1 + torch.rand(NODES, generator=generator, dtype=torch.float64),
        0.5 + 0.5 * torch.rand(NODES, generator=generator, dtype=torch.float64),
    )
    for tensor in arguments:
        tensor.requires_grad_()
    assert gradcheck(step, arguments)
    assert gradgradcheck(step, arguments)


def test_steps_under_vmap_equal_the_batched_steps() -> None:
    hamiltonian = order_rate()
    value_next = torch.stack([terminal_values(), 0.7 * terminal_values()])
    density = torch.stack([densities(), densities().flip(-1)])

    def both(value_next: torch.Tensor, density: torch.Tensor) -> torch.Tensor:
        value = step_backward(hamiltonian, value_next)
        return step_forward(hamiltonian, density, value)

    mapped = torch.func.vmap(both)(value_next, density)

    torch.testing.assert_close(mapped, both(value_next, density))


# Argument checks.


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        ({"hamiltonian": torch.nn.Identity()}, TypeError, "to be a Hamiltonian"),
        ({"step_size": 0.0}, ValueError, "step_size > 0"),
        ({"step_size": math.nan}, ValueError, "step_size to be finite"),
        ({"spacing": -1.0}, ValueError, "spacing > 0"),
        ({"newton_iterations": 0}, ValueError, "newton_iterations >= 1"),
        ({"newton_iterations": True}, TypeError, "newton_iterations"),
        (
            {"demand": torch.ones(NODES, dtype=torch.float32)},
            TypeError,
            "one dtype",
        ),
        (
            {"fill_factor": torch.ones(NODES, dtype=torch.int64)},
            TypeError,
            "floating-point",
        ),
        ({"value_next": torch.tensor(1.0).double()}, ValueError, "got a scalar"),
        (
            {"running_cost": torch.zeros(NODES, 5, dtype=torch.float64)},
            ValueError,
            "one grid size",
        ),
        ({"demand": torch.ones(2, dtype=torch.float64)}, ValueError, "broadcast"),
    ],
)
def test_hjb_step_rejects_invalid_arguments(
    overrides: dict[str, object], error: type[Exception], message: str
) -> None:
    hamiltonian = order_rate()
    demand, diffusion = node_inputs()
    arguments: dict[str, object] = {
        "value_next": terminal_values(),
        "running_cost": hamiltonian.running_cost(GRID),
        "hamiltonian": hamiltonian,
        "demand": demand,
        "diffusion": diffusion,
        "step_size": STEP,
        "spacing": GRID.spacing,
    }
    arguments.update(overrides)

    with pytest.raises(error, match=message):
        hjb_step(**arguments)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        ({"step_size": -STEP}, ValueError, "step_size > 0"),
        ({"spacing": math.inf}, ValueError, "spacing to be finite"),
        ({"hamiltonian": None}, TypeError, "to be a Hamiltonian"),
        (
            {"value": torch.zeros(NODES, 5, dtype=torch.float64)},
            ValueError,
            "one grid size",
        ),
    ],
)
def test_fokker_planck_step_rejects_invalid_arguments(
    overrides: dict[str, object], error: type[Exception], message: str
) -> None:
    demand, diffusion = node_inputs()
    arguments: dict[str, object] = {
        "density": densities(),
        "value": terminal_values(),
        "hamiltonian": order_rate(),
        "demand": demand,
        "diffusion": diffusion,
        "step_size": STEP,
        "spacing": GRID.spacing,
    }
    arguments.update(overrides)

    with pytest.raises(error, match=message):
        fokker_planck_step(**arguments)  # type: ignore[arg-type]


@pytest.mark.gpu
def test_steps_reject_tensors_on_two_devices() -> None:
    hamiltonian = order_rate()
    demand, diffusion = node_inputs()

    with pytest.raises(ValueError, match="one device"):
        step_backward(hamiltonian, terminal_values(device="cuda"), demand=demand)
    with pytest.raises(ValueError, match="one device"):
        fokker_planck_step(
            densities(device="cuda"),
            terminal_values(),
            hamiltonian=hamiltonian,
            demand=demand,
            diffusion=diffusion,
            step_size=STEP,
            spacing=GRID.spacing,
        )
