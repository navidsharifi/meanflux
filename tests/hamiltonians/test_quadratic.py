"""Tests for `meanflux.hamiltonians.quadratic`.

The properties shared by every Hamiltonian are tested in
`tests/core/test_hamiltonian_base.py`. These tests cover the formulas of
the two classes: their running costs, their order rates and the drifts of
the Engquist-Osher splitting.
"""

from collections.abc import Callable

import pytest
import torch

from meanflux import Grid, LinearQuadraticHamiltonian, OrderRateHamiltonian
from tests.oracles import cell_average

HOLDING = (0.1, 0.3, 0.2)
BACKLOG = (1.0, 2.0, 4.0)

# Zero is a grid point, a cell face, inside a cell, and off the grid.
GRIDS = {
    "node": Grid(lower=-1.0, upper=2.0, size=13),
    "face": Grid(lower=-1.125, upper=1.875, size=13),
    "inside": Grid(lower=-0.93, upper=2.07, size=13),
    "outside": Grid(lower=0.5, upper=3.5, size=13),
}


def order_rate() -> OrderRateHamiltonian:
    return OrderRateHamiltonian(
        torch.tensor([1.0, 2.0, 0.5], dtype=torch.float64),
        torch.tensor(HOLDING, dtype=torch.float64),
        torch.tensor(BACKLOG, dtype=torch.float64),
    )


def linear_quadratic() -> LinearQuadraticHamiltonian:
    return LinearQuadraticHamiltonian(
        torch.tensor([1.0, 2.0, 0.5], dtype=torch.float64),
        torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64),
        torch.tensor([0.0, 1.0, -1.0], dtype=torch.float64),
    )


@pytest.mark.parametrize("where", sorted(GRIDS))
def test_order_rate_running_cost_is_the_exact_cell_average(where: str) -> None:
    grid = GRIDS[where]

    cost = order_rate().running_cost(grid)

    def integrand(h: float, b: float) -> Callable[[float], float]:
        return lambda x: h * max(x, 0.0) + b * max(-x, 0.0)

    expected = torch.tensor(
        [
            [
                cell_average(integrand(h, b), centre, grid.spacing)
                for centre in grid.points(dtype=torch.float64).tolist()
            ]
            for h, b in zip(HOLDING, BACKLOG, strict=True)
        ],
        dtype=torch.float64,
    )
    torch.testing.assert_close(cost, expected, rtol=1e-13, atol=1e-14)


def test_order_rate_running_cost_of_full_cells_is_the_value_at_the_centre() -> None:
    grid = GRIDS["inside"]
    points = grid.points(dtype=torch.float64)
    hamiltonian = order_rate()

    cost = hamiltonian.running_cost(grid)

    left, right = points - grid.spacing / 2, points + grid.spacing / 2
    stock, short = left >= 0, right <= 0
    holding = hamiltonian.holding_cost[:, None]
    backlog = hamiltonian.backlog_cost[:, None]
    assert torch.equal(cost[:, stock], (holding * points)[:, stock])
    assert torch.equal(cost[:, short], (backlog * -points)[:, short])
    # Exactly one cell contains zero.
    middle = ~(stock | short)
    assert int(middle.sum()) == 1


@pytest.mark.parametrize("where", sorted(GRIDS))
def test_linear_quadratic_running_cost_is_the_exact_cell_average(where: str) -> None:
    grid = GRIDS[where]

    cost = linear_quadratic().running_cost(grid)

    def integrand(h: float, target: float) -> Callable[[float], float]:
        return lambda x: 0.5 * h * (x - target) ** 2

    expected = torch.tensor(
        [
            [
                cell_average(integrand(h, target), centre, grid.spacing)
                for centre in grid.points(dtype=torch.float64).tolist()
            ]
            for h, target in ((0.5, 0.0), (1.0, 1.0), (2.0, -1.0))
        ],
        dtype=torch.float64,
    )
    torch.testing.assert_close(cost, expected, rtol=1e-13, atol=1e-14)


def test_running_cost_converges_to_the_point_values_of_a_smooth_cost() -> None:
    hamiltonian = linear_quadratic()
    coarse = Grid(lower=-1.0, upper=1.0, size=11)
    fine = Grid(lower=-1.0, upper=1.0, size=21)

    def gap(grid: Grid) -> float:
        points = grid.points(dtype=torch.float64)
        deviation = points - hamiltonian.target[:, None]
        point_values = 0.5 * hamiltonian.deviation_cost[:, None] * deviation**2
        return float((hamiltonian.running_cost(grid) - point_values).abs().max())

    # The average of the cost exceeds its centre value by the deviation cost
    # times spacing^2 / 24, so halving the spacing divides the gap by 4.
    assert gap(coarse) / gap(fine) == pytest.approx(4.0)


def test_orders_are_nonnegative_and_vanish_for_a_nonnegative_momentum() -> None:
    momentum = torch.linspace(-3.0, 3.0, 13, dtype=torch.float64).expand(3, 13)

    rate = order_rate().order_rate(momentum)

    assert bool((rate >= 0).all())
    assert not rate[:, 6:].any()


def test_linear_quadratic_orders_are_linear_in_the_momentum() -> None:
    momentum = torch.linspace(-3.0, 3.0, 13, dtype=torch.float64).expand(3, 13)
    fill = torch.tensor([1.0, 0.5, 0.25], dtype=torch.float64)

    rate = linear_quadratic().order_rate(momentum, fill)

    expected = -fill[:, None] * momentum / torch.tensor([[1.0], [2.0], [0.5]])
    torch.testing.assert_close(rate, expected.double(), rtol=1e-15, atol=0.0)


@pytest.mark.parametrize("factory", [order_rate, linear_quadratic])
def test_drifts_are_netted_before_the_split(factory: object) -> None:
    hamiltonian = factory()  # type: ignore[operator]
    momentum = torch.linspace(-4.0, 3.0, 57, dtype=torch.float64).expand(3, 57)
    demand = torch.tensor([1.0, 2.5, 0.5], dtype=torch.float64)

    upward, downward = hamiltonian.upwind_drifts(momentum, momentum, demand)

    # Where the differences agree, at most one of the two drifts is active,
    # and together they make the absolute optimal drift. A split term by
    # term would add the order and the demand drifts instead.
    drift = -hamiltonian.momentum_derivative(momentum, demand)
    assert not (upward * downward).any()
    torch.testing.assert_close(upward + downward, drift.abs(), rtol=0.0, atol=0.0)


def test_order_rate_drifts_without_demand_only_move_the_state_up() -> None:
    momentum = torch.linspace(-3.0, 3.0, 13, dtype=torch.float64).expand(3, 13)

    upward, downward = order_rate().upwind_drifts(momentum, momentum, 0.0)

    assert not downward.any()
    torch.testing.assert_close(
        upward, order_rate().order_rate(momentum), rtol=0.0, atol=0.0
    )


def test_forward_is_the_proposal_hamiltonian() -> None:
    hamiltonian = order_rate()
    points = torch.tensor([-1.0, 0.0, 2.0], dtype=torch.float64)
    momentum = torch.tensor([[-2.0, 0.5, -1.0]], dtype=torch.float64).expand(3, 3)
    demand = torch.tensor([1.0, 2.0, 0.0], dtype=torch.float64)
    fill = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float64)

    value = hamiltonian(points, momentum, demand, fill)

    ordering = torch.tensor([[1.0], [2.0], [0.5]], dtype=torch.float64)
    shortfall = (-momentum).clamp(min=0)
    expected = (
        demand[:, None] * momentum
        + fill[:, None] ** 2 / (2 * ordering) * shortfall**2
        - hamiltonian.holding_cost[:, None] * points.clamp(min=0)
        - hamiltonian.backlog_cost[:, None] * (-points).clamp(min=0)
    )
    torch.testing.assert_close(value, expected, rtol=1e-15, atol=1e-15)
