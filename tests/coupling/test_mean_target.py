"""Tests for `meanflux.coupling.mean_target`.

The cell averages are compared with numerical quadrature of the formula at
a mean computed in exact rational arithmetic. The closed-form equilibrium
of the mean-target linear-quadratic game in `tests/oracles.py` is checked
against its long-horizon limit and its own equations, and then against
the implicit steps of `meanflux.numerics`, which converge to it at first
order along its densities.
"""

import itertools
import math
from fractions import Fraction
from typing import Any

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from torch import nn
from torch.autograd import gradcheck, gradgradcheck

from meanflux import (
    Grid,
    LinearQuadraticHamiltonian,
    MeanTargetCouplingCost,
)
from meanflux.numerics import fokker_planck_step, hjb_step, midpoint
from tests.fixture_types import HostSyncCounter, OperationCounter
from tests.oracles import (
    LinearQuadraticEquilibrium,
    cell_average,
    linear_quadratic_equilibrium,
)
from tests.tolerances import rounding_tolerance

GRID = Grid(lower=-2.0, upper=4.0, size=13)

# Tensor operations of one call on 3 nodes of 13 points, pinned (see
# `test_operation_count_is_fixed`).
OPERATIONS = 10

# The game of the convergence tests, and its exact equilibrium.
GAME: dict[str, Any] = {
    "ordering_cost": 1.0,
    "deviation_cost": 1.0,
    "target": 2.0,
    "coupling_deviation_cost": 2.0,
    "mean_weight": 0.5,
    "demand": 0.5,
    "volatility": 0.6,
    "initial_mean": 0.0,
    "initial_variance": 0.49,
}


def random_density(*batch: int, generator_seed: int = 0) -> torch.Tensor:
    """Return nonnegative densities of mass one on `GRID`."""
    generator = torch.Generator().manual_seed(generator_seed)
    density = torch.rand(*batch, GRID.size, generator=generator, dtype=torch.float64)
    return density / midpoint(density, spacing=GRID.spacing).unsqueeze(-1)


def exact_mean(density: list[float]) -> Fraction:
    r"""Return $h \sum_i x_i m_i$ in rational arithmetic."""
    spacing = Fraction(GRID.spacing)
    lower = Fraction(GRID.lower)
    return spacing * sum(
        (lower + index * spacing) * Fraction(value)
        for index, value in enumerate(density)
    )


def test_cell_averages_match_quadrature_at_the_exact_mean() -> None:
    density = random_density(1)
    coupling_cost = MeanTargetCouplingCost(1.5, -0.7, dtype=torch.float64)

    cost = coupling_cost(density, grid=GRID)

    target = -0.7 * float(exact_mean(density[0].tolist()))
    points = GRID.points(dtype=torch.float64).tolist()
    expected = [
        cell_average(lambda x: 0.75 * (x - target) ** 2, point, GRID.spacing)
        for point in points
    ]
    torch.testing.assert_close(
        cost[0], torch.tensor(expected, dtype=torch.float64), rtol=1e-12, atol=1e-12
    )


def test_cost_keeps_device_and_dtype(device: torch.device, dtype: torch.dtype) -> None:
    density = random_density(2, 3).to(dtype=dtype, device=device)
    coupling_cost = MeanTargetCouplingCost(
        torch.tensor([1.0, 2.0, 0.5], dtype=dtype, device=device),
        torch.tensor([0.5, 0.0, -1.0], dtype=dtype, device=device),
    )

    cost = coupling_cost(density, grid=GRID)

    reference = MeanTargetCouplingCost(
        torch.tensor([1.0, 2.0, 0.5], dtype=torch.float64),
        torch.tensor([0.5, 0.0, -1.0], dtype=torch.float64),
    )(density.cpu().double(), grid=GRID)
    assert (cost.dtype, cost.device) == (dtype, density.device)
    assert float((cost.cpu().double() - reference).abs().max()) <= rounding_tolerance(
        dtype
    ) * float(reference.abs().max())


def test_without_mean_weight_it_is_the_linear_quadratic_running_cost() -> None:
    coupling_cost = MeanTargetCouplingCost(2.0, 0.0, dtype=torch.float64)
    hamiltonian = LinearQuadraticHamiltonian(1.0, 2.0, 0.0, dtype=torch.float64)

    torch.testing.assert_close(
        coupling_cost(random_density(1), grid=GRID)[0], hamiltonian.running_cost(GRID)
    )


@given(seed=st.integers(0, 2**31 - 1), mean_weight=st.floats(-2.0, 2.0))
def test_monotonicity_pairing_is_minus_kappa_theta_times_the_squared_gap(
    seed: int, mean_weight: float
) -> None:
    first, second = random_density(2, generator_seed=seed)
    coupling_cost = MeanTargetCouplingCost(1.5, mean_weight, dtype=torch.float64)

    difference = coupling_cost(first[None], grid=GRID) - coupling_cost(
        second[None], grid=GRID
    )
    pairing = midpoint(difference[0] * (first - second), spacing=GRID.spacing)

    points = GRID.points(dtype=torch.float64)
    gap = midpoint(points * (first - second), spacing=GRID.spacing)
    expected = -1.5 * mean_weight * gap * gap
    assert float((pairing - expected).abs()) <= 1e-12


def test_batched_cost_equals_looped_costs() -> None:
    density = random_density(4, 3)
    deviation_cost = torch.rand(4, 3, dtype=torch.float64)
    mean_weight = torch.randn(4, 3, dtype=torch.float64)

    batched = MeanTargetCouplingCost(deviation_cost, mean_weight)(density, grid=GRID)

    for scenario, node in itertools.product(range(4), range(3)):
        looped = MeanTargetCouplingCost(
            deviation_cost[scenario, node], mean_weight[scenario, node]
        )(density[scenario, node][None], grid=GRID)
        torch.testing.assert_close(batched[scenario, node], looped[0])


def test_coefficients_and_density_broadcast() -> None:
    density = random_density(5, 1)
    coupling_cost = MeanTargetCouplingCost(
        torch.ones(2, 1, 1, dtype=torch.float64), 0.5, dtype=torch.float64
    )

    assert coupling_cost(density, grid=GRID).shape == (2, 5, 1, GRID.size)


def test_mean_is_the_first_moment_of_the_cells() -> None:
    density = torch.zeros(1, GRID.size, dtype=torch.float64)
    density[0, 9] = 1.0 / GRID.spacing
    coupling_cost = MeanTargetCouplingCost(2.0, 1.0, dtype=torch.float64)

    cost = coupling_cost(density, grid=GRID)

    # All the mass sits in the cell of x = 2.5, the target, where only the
    # spread of the cell remains.
    torch.testing.assert_close(
        cost[0, 9], torch.tensor(GRID.spacing**2 / 12.0, dtype=torch.float64)
    )


def test_gradients_with_respect_to_every_input() -> None:
    density = random_density(2, 1).requires_grad_()
    deviation_cost = torch.tensor([1.5], dtype=torch.float64, requires_grad=True)
    mean_weight = torch.tensor([-0.4], dtype=torch.float64, requires_grad=True)

    def cost(*inputs: torch.Tensor) -> torch.Tensor:
        coupling_cost = MeanTargetCouplingCost(inputs[1], inputs[2])
        value: torch.Tensor = coupling_cost(inputs[0], grid=GRID)
        return value

    arguments = (density, deviation_cost, mean_weight)
    assert gradcheck(cost, arguments)
    assert gradgradcheck(cost, arguments)


def test_parameters_receive_gradients() -> None:
    mean_weight = nn.Parameter(torch.tensor([0.5], dtype=torch.float64))
    coupling_cost = MeanTargetCouplingCost(2.0, mean_weight, dtype=torch.float64)

    coupling_cost(random_density(1), grid=GRID).sum().backward()

    assert mean_weight.grad is not None
    assert bool(mean_weight.grad.abs() > 0)


def test_cost_under_vmap_equals_the_batched_cost() -> None:
    density = random_density(4, 3)
    coupling_cost = MeanTargetCouplingCost(1.5, 0.5, dtype=torch.float64)

    mapped = torch.func.vmap(lambda m: coupling_cost(m, grid=GRID))(density)

    torch.testing.assert_close(mapped, coupling_cost(density, grid=GRID))


def test_cost_never_reads_the_device(
    host_sync_counter: HostSyncCounter,
) -> None:
    density = random_density(4, 3).requires_grad_()
    coupling_cost = MeanTargetCouplingCost(1.5, 0.5, dtype=torch.float64)

    with host_sync_counter() as syncs:
        cost = coupling_cost(density, grid=GRID)
        torch.autograd.grad(cost.sum(), density)

    assert syncs == []


def test_operation_count_is_fixed(operation_counter: OperationCounter) -> None:
    density = random_density(64, 3)
    coupling_cost = MeanTargetCouplingCost(1.5, 0.5, dtype=torch.float64)

    with operation_counter() as operations:
        coupling_cost(density, grid=GRID)

    assert len(operations) == OPERATIONS


@pytest.mark.parametrize(
    ("arguments", "error", "message"),
    [
        ((-1.0, 0.5), ValueError, "deviation_cost to be finite and nonnegative"),
        ((1.0, math.nan), ValueError, "mean_weight to be finite"),
    ],
)
def test_validation_rejects_values_out_of_range(
    arguments: tuple[float, float], error: type[Exception], message: str
) -> None:
    tensors = [torch.tensor(value) for value in arguments]
    MeanTargetCouplingCost(*tensors)

    with pytest.raises(error, match=message):
        MeanTargetCouplingCost(*tensors, validate=True)


def test_constructor_rejects_bad_metadata() -> None:
    with pytest.raises(TypeError, match="one dtype"):
        MeanTargetCouplingCost(torch.tensor(1.0), torch.tensor(0.5).double())
    with pytest.raises(ValueError, match="do not broadcast"):
        MeanTargetCouplingCost(torch.ones(2), torch.ones(3))
    with pytest.raises(ValueError, match="finite"):
        MeanTargetCouplingCost(math.inf, 0.5)


# The closed-form equilibrium of the mean-target game.


def equilibrium(
    horizon: float, steps: int, **changes: float
) -> LinearQuadraticEquilibrium:
    return linear_quadratic_equilibrium(
        horizon=horizon, steps=steps, **{**GAME, **changes}
    )


def test_equilibrium_meets_its_terminal_and_initial_conditions() -> None:
    solution = equilibrium(1.0, 20, terminal_curvature=0.5, terminal_slope=0.3)

    assert solution.curvature[-1].item() == pytest.approx(0.5, abs=1e-14)
    assert solution.slope[-1].item() == pytest.approx(0.3, abs=1e-12)
    assert solution.offset[-1].item() == 0.0
    assert solution.mean[0].item() == GAME["initial_mean"]
    assert solution.variance[0].item() == GAME["initial_variance"]


@pytest.mark.parametrize("mean_weight", [-1.0, 0.0, 0.5, 1.2])
def test_equilibrium_follows_the_stationary_game_in_the_middle_of_a_long_horizon(
    mean_weight: float,
) -> None:
    solution = equilibrium(40.0, 400, mean_weight=mean_weight)

    # Away from both ends the solution is close to the stationary game, of
    # mean h x / (h + kappa (1 - theta)) and variance sigma^2 c / (2 beta),
    # beta = sqrt((h + kappa) c). The gap of the mean decays like
    # exp(-sqrt((h + kappa (1 - theta)) / c) t), slowest for the largest
    # theta, 1e-7 at t = 20 here.
    h, kappa, c = GAME["deviation_cost"], GAME["coupling_deviation_cost"], 1.0
    mean = h * GAME["target"] / (h + kappa * (1.0 - mean_weight))
    variance = GAME["volatility"] ** 2 * c / (2.0 * math.sqrt((h + kappa) * c))
    assert solution.mean[200].item() == pytest.approx(mean, abs=1e-5)
    assert solution.variance[200].item() == pytest.approx(variance, abs=1e-12)


def test_equilibrium_solves_its_equations_to_second_order() -> None:
    def residuals(steps: int) -> float:
        solution = equilibrium(1.0, steps)
        dt = 1.0 / steps
        p, s, mean = solution.curvature, solution.slope, solution.mean
        c, demand = GAME["ordering_cost"], GAME["demand"]
        centred = slice(1, -1)
        mean_rate = (mean[2:] - mean[:-2]) / (2 * dt)
        slope_rate = (s[2:] - s[:-2]) / (2 * dt)
        mean_gap = mean_rate + (p[centred] * mean[centred] + s[centred]) / c + demand
        slope_gap = slope_rate - (
            demand * p[centred]
            + p[centred] * s[centred] / c
            + GAME["deviation_cost"] * GAME["target"]
            + GAME["coupling_deviation_cost"] * GAME["mean_weight"] * mean[centred]
        )
        return max(float(mean_gap.abs().max()), float(slope_gap.abs().max()))

    coarse, fine = residuals(50), residuals(100)
    assert fine < 1e-3
    assert 3.5 < coarse / fine < 4.5


def discrete_errors(size: int, steps: int) -> tuple[float, float, float]:
    """March the implicit steps along the exact densities, return the errors.

    The HJB steps run backward with the coupling cost of the exact density
    at the time of each step. The FP steps then run forward under the
    values found. The errors are those of the value at time zero inside the
    bulk of the density, and of the mean and the variance at the horizon.
    """
    horizon = 1.0
    grid = Grid(lower=-6.0, upper=8.0, size=size)
    points = grid.points(dtype=torch.float64)
    solution = equilibrium(horizon, steps)
    density = solution.density(points)
    density = density / midpoint(density, spacing=grid.spacing).unsqueeze(-1)
    hamiltonian = LinearQuadraticHamiltonian(
        GAME["ordering_cost"],
        GAME["deviation_cost"],
        GAME["target"],
        dtype=torch.float64,
    )
    coupling_cost = MeanTargetCouplingCost(
        GAME["coupling_deviation_cost"], GAME["mean_weight"], dtype=torch.float64
    )
    options = {
        "hamiltonian": hamiltonian,
        "demand": torch.tensor([GAME["demand"]], dtype=torch.float64),
        "diffusion": torch.tensor([GAME["volatility"] ** 2 / 2], dtype=torch.float64),
        "step_size": horizon / steps,
        "spacing": grid.spacing,
    }
    running_cost = hamiltonian.running_cost(grid)
    values = [torch.zeros(1, size, dtype=torch.float64)]
    for index in range(steps - 1, -1, -1):
        cost = running_cost + coupling_cost(density[index][None], grid=grid)
        values.append(hjb_step(values[-1], cost, newton_iterations=8, **options))  # type: ignore[arg-type]
    values.reverse()
    current = density[0][None]
    for index in range(steps):
        current = fokker_planck_step(current, values[index], **options)  # type: ignore[arg-type]
    mean = midpoint(points * current, spacing=grid.spacing)
    variance = midpoint((points - mean) ** 2 * current, spacing=grid.spacing)
    bulk = (points > -2.5) & (points < 4.0)
    value_error = (values[0][0] - solution.value(points)[0])[bulk].abs().max()
    return (
        float(value_error),
        abs(float(mean) - float(solution.mean[-1])),
        abs(float(variance) - float(solution.variance[-1])),
    )


def test_implicit_steps_converge_to_the_equilibrium_at_first_order() -> None:
    coarse = discrete_errors(141, 25)
    fine = discrete_errors(281, 50)

    assert fine[0] < 0.06
    assert fine[1] < 4e-3
    assert fine[2] < 0.02
    for before, after in zip(coarse, fine, strict=True):
        assert 1.7 < before / after < 2.3
