"""Tests for `simulate_firms` of `tests/oracles.py`, the simulation of N firms.

Each test gives the firms a feedback under which the law of an inventory
is known, so the simulation is checked on its own before a solver is
compared with it. With an order rate that does not depend on the inventory
a firm follows a Brownian motion with drift, which the Euler-Maruyama
scheme samples without bias, and with a linear one the mean of the scheme
follows a linear recursion. Every comparison uses the confidence band of
`tests/tolerances.py` over the replications.
"""

import math
from typing import Any

import torch

from tests.oracles import (
    FirmSimulation,
    exact_partial_moment,
    gaussian_density,
    gaussian_partial_moment,
    simulate_firms,
)
from tests.tolerances import confidence_band, rounding_tolerance

LOWER = -6.0
SPACING = 0.05
SIZE = 281
STEP_SIZE = 0.1
STEPS = 10
SUBSTEPS = 2
INITIAL_MEAN = 1.0
INITIAL_DEVIATION = 0.8


def grid_points() -> torch.Tensor:
    """Return the grid points, shape `(SIZE,)`, in float64."""
    return LOWER + SPACING * torch.arange(SIZE, dtype=torch.float64)


def times() -> torch.Tensor:
    """Return the time points, shape `(STEPS + 1,)`, in float64."""
    return STEP_SIZE * torch.arange(STEPS + 1, dtype=torch.float64)


def simulate(order_rate: torch.Tensor, **changes: Any) -> FirmSimulation:
    """Simulate with the feedback `order_rate`, arguments replaced by `changes`.

    By default the nodes are independent roots without demand, every firm
    starts from the normal law of `INITIAL_MEAN` and `INITIAL_DEVIATION`,
    and 64 replications hold 1024 firms per node. Numbers and lists are
    converted to tensors with the dtype and on the device of `order_rate`.
    """
    options: dict[str, Any] = {"dtype": order_rate.dtype, "device": order_rate.device}
    arguments: dict[str, Any] = {
        "initial_density": gaussian_density(
            grid_points(), SPACING, mean=INITIAL_MEAN, deviation=INITIAL_DEVIATION
        ),
        "supplier": [None],
        "lower": LOWER,
        "spacing": SPACING,
        "step_size": STEP_SIZE,
        "demand": 0.0,
        "volatility": 0.5,
        "fill_factor": 1.0,
        "population_weight": 1.0,
        "rationing": False,
        "num_firms": 1024,
        "num_replications": 64,
        "substeps": SUBSTEPS,
        "generator": torch.Generator(device=order_rate.device).manual_seed(0),
    }
    arguments.update(changes)
    for name in (
        "initial_density",
        "demand",
        "volatility",
        "fill_factor",
        "population_weight",
    ):
        arguments[name] = torch.as_tensor(arguments[name]).to(**options)
    return simulate_firms(order_rate, **arguments)


def constant_feedback(rates: list[float]) -> torch.Tensor:
    """Return an order rate that is constant at every node, one rate per node."""
    feedback = torch.tensor(rates, dtype=torch.float64)
    return feedback[:, None, None].expand(len(rates), STEPS + 1, SIZE)


def gaussian_moments(
    mean: torch.Tensor, variance: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Return the stockout probability and the expected backlog of normal laws.

    Args:
        mean: Means, of any shape.
        variance: Variances, of the same shape.

    Returns:
        $P(X \le 0)$ and $E[X^-]$ of every law, of the shape of `mean`.
    """
    moments = [
        [
            gaussian_partial_moment(
                0.0, mean=float(m), deviation=math.sqrt(float(v)), order=order
            )
            for m, v in zip(mean.flatten(), variance.flatten(), strict=True)
        ]
        for order in (0, 1)
    ]
    stockout, backlog = (
        torch.tensor(values, dtype=torch.float64).reshape(mean.shape)
        for values in moments
    )
    return stockout, backlog


def assert_within_band(samples: torch.Tensor, expected: torch.Tensor) -> None:
    """Assert that every expectation lies in the confidence band of the samples."""
    mean, width = confidence_band(samples.cpu().double())
    gap = (mean - expected).abs()
    assert bool((gap <= width + rounding_tolerance(samples.dtype)).all())


def test_firms_start_from_the_cell_constant_initial_density(
    device: torch.device, dtype: torch.dtype
) -> None:
    # Nine cells with zero inside the fourth, and two nodes with different
    # densities.
    lower, spacing = -1.3, 0.4
    density = torch.rand(2, 9, generator=torch.Generator().manual_seed(3)).double()
    density = density / (spacing * density.sum(dim=-1, keepdim=True))
    order_rate = torch.zeros(2, 3, 9, dtype=dtype, device=device)

    simulation = simulate(
        order_rate,
        initial_density=density,
        supplier=[None, None],
        lower=lower,
        spacing=spacing,
    )

    for order, samples in enumerate(
        (simulation.stockout_probability, simulation.expected_backlog)
    ):
        assert samples.shape == (64, 2, 3)
        assert samples.dtype == dtype
        assert samples.device.type == device.type
        expected = torch.tensor(
            [
                exact_partial_moment(
                    row.tolist(), 0.0, lower=lower, spacing=spacing, order=order
                )
                for row in density
            ],
            dtype=torch.float64,
        )
        assert_within_band(samples[..., 0], expected)
    assert simulation.expected_order_rate.shape == (64, 2, 3)
    assert simulation.expected_order_rate.dtype == dtype
    assert simulation.expected_order_rate.device.type == device.type


def test_firms_without_orders_follow_a_brownian_motion_with_drift() -> None:
    demand, volatility = 0.7, 0.5
    order_rate = constant_feedback([0.0])

    simulation = simulate(order_rate, demand=[[demand]], volatility=volatility)

    # A value drawn uniformly in a cell adds the variance h^2 / 12.
    mean = INITIAL_MEAN - demand * times()
    variance = INITIAL_DEVIATION**2 + SPACING**2 / 12.0 + volatility**2 * times()
    stockout, backlog = gaussian_moments(mean, variance)
    assert_within_band(simulation.stockout_probability, stockout.unsqueeze(0))
    assert_within_band(simulation.expected_backlog, backlog.unsqueeze(0))


def test_firms_play_the_bilinear_interpolant_of_the_order_rate() -> None:
    # A feedback that is linear in the inventory and in time is its own
    # interpolant. The drift is then linear in the inventory, so the mean
    # of the Euler-Maruyama scheme follows the same recursion as a firm
    # without noise. The given demand and fill factor are paths in time.
    level, slope, trend = 1.0, -0.5, 0.3
    points = grid_points()
    order_rate = (level + slope * points + trend * times()[:, None]).unsqueeze(0)
    demand = 0.4 + 0.5 * times()
    fill = 0.9 - 0.3 * times()

    simulation = simulate(
        order_rate, demand=demand.unsqueeze(0), fill_factor=fill.unsqueeze(0)
    )

    density = gaussian_density(
        points, SPACING, mean=INITIAL_MEAN, deviation=INITIAL_DEVIATION
    )
    mean = float((points * density).sum()) * SPACING
    step = STEP_SIZE / SUBSTEPS
    expected = []
    for substep in range(STEPS * SUBSTEPS + 1):
        time = substep * step
        rate = level + slope * mean + trend * time
        if substep % SUBSTEPS == 0:
            expected.append(rate)
        mean += ((0.9 - 0.3 * time) * rate - (0.4 + 0.5 * time)) * step
    assert_within_band(
        simulation.expected_order_rate,
        torch.tensor([expected], dtype=torch.float64),
    )


def test_orders_of_the_customers_are_the_demand_of_their_supplier() -> None:
    # A root with two customers that order at constant rates, without
    # rationing. Every firm follows a Brownian motion with a known drift.
    # The weight of the root is not used.
    rates = torch.tensor([0.0, 0.9, 0.4], dtype=torch.float64)
    weight = torch.tensor([7.0, 1.5, 0.5], dtype=torch.float64)
    demand = torch.tensor([0.2, 0.6, 0.3], dtype=torch.float64)
    fill = torch.tensor([1.0, 0.8, 0.5], dtype=torch.float64)
    volatility = torch.tensor([0.5, 0.4, 0.6], dtype=torch.float64)

    simulation = simulate(
        constant_feedback(rates.tolist()),
        supplier=[None, 0, 0],
        demand=demand.unsqueeze(-1),
        fill_factor=fill.unsqueeze(-1),
        volatility=volatility,
        population_weight=weight,
    )

    total = demand.clone()
    total[0] += weight[1] * rates[1] + weight[2] * rates[2]
    drift = fill * rates - total
    mean = INITIAL_MEAN + drift[:, None] * times()
    variance = (
        INITIAL_DEVIATION**2 + SPACING**2 / 12.0 + volatility[:, None] ** 2 * times()
    )
    stockout, backlog = gaussian_moments(mean, variance)
    assert_within_band(simulation.stockout_probability, stockout)
    assert_within_band(simulation.expected_backlog, backlog)
    error = (simulation.expected_order_rate - rates[:, None]).abs().amax()
    assert float(error) < rounding_tolerance(torch.float64)


def test_rationed_orders_are_filled_only_by_a_supplier_in_stock() -> None:
    # The root orders exactly its demand and has no noise, so its firms do
    # not move and a fixed fraction of them is out of stock. A customer is
    # served at every step with the probability that its partner holds
    # stock. Its inventory is then close to normal, with the variance of
    # the served orders added to that of the Brownian motion.
    rate, weight, fill = 1.25, 2.0, 0.8
    demand = torch.tensor([0.5, 0.4], dtype=torch.float64)
    volatility = torch.tensor([0.0, 0.5], dtype=torch.float64)
    points = grid_points()
    density = torch.stack(
        [
            gaussian_density(points, SPACING, mean=0.3, deviation=1.0),
            gaussian_density(
                points, SPACING, mean=INITIAL_MEAN, deviation=INITIAL_DEVIATION
            ),
        ]
    )

    simulation = simulate(
        constant_feedback([float(demand[0]) + weight * rate, rate]),
        initial_density=density,
        supplier=[None, 0],
        demand=demand.unsqueeze(-1),
        fill_factor=torch.tensor([[1.0], [fill]]),
        volatility=volatility,
        population_weight=weight,
        rationing=True,
    )

    out_of_stock = exact_partial_moment(
        density[0].tolist(), 0.0, lower=LOWER, spacing=SPACING, order=0
    )
    assert_within_band(
        simulation.stockout_probability[:, 0],
        torch.full((STEPS + 1,), out_of_stock, dtype=torch.float64),
    )
    served = 1.0 - out_of_stock
    step = STEP_SIZE / SUBSTEPS
    mean = INITIAL_MEAN + (fill * served * rate - float(demand[1])) * times()
    variance = (
        INITIAL_DEVIATION**2
        + SPACING**2 / 12.0
        + (
            float(volatility[1]) ** 2
            + (fill * rate) ** 2 * served * out_of_stock * step
        )
        * times()
    )
    stockout, backlog = gaussian_moments(mean, variance)
    assert_within_band(simulation.stockout_probability[:, 1], stockout)
    assert_within_band(simulation.expected_backlog[:, 1], backlog)
    # Without rationing the customer would be served in full, far outside
    # the band.
    unrationed, _ = gaussian_moments(
        INITIAL_MEAN + (fill * rate - float(demand[1])) * times(), variance
    )
    estimate, width = confidence_band(simulation.stockout_probability[:, 1])
    assert float((estimate - unrationed).abs()[-1]) > 5.0 * float(width[-1])


def test_fluctuations_decay_like_the_square_root_of_the_number_of_firms() -> None:
    # Two tiers with rationing and a feedback that falls with the
    # inventory. The variance of a sample mean between the replications is
    # of the order 1 / N, although the firms of a replication interact, so
    # 16 times as many firms divide it by 16.
    points = grid_points()
    feedback = 0.6 * (1.5 - points).clamp(min=0.0)
    order_rate = feedback.expand(2, STEPS + 1, SIZE)
    variances = []
    for num_firms in (64, 1024):
        simulation = simulate(
            order_rate,
            supplier=[None, 0],
            demand=[[0.2], [0.5]],
            rationing=True,
            num_firms=num_firms,
            num_replications=128,
        )
        variances.append(
            torch.stack(
                [
                    simulation.stockout_probability.var(dim=0).mean(),
                    simulation.expected_backlog.var(dim=0).mean(),
                ]
            )
        )

    ratio = variances[0] / variances[1]
    assert bool(((ratio > 8.0) & (ratio < 32.0)).all())


def test_simulation_is_reproducible_from_the_seed_of_its_generator() -> None:
    points = grid_points()
    order_rate = (0.6 * (1.5 - points).clamp(min=0.0)).expand(2, STEPS + 1, SIZE)
    arguments: dict[str, Any] = {
        "supplier": [None, 0],
        "demand": [[0.2], [0.5]],
        "rationing": True,
        "num_firms": 32,
        "num_replications": 4,
    }

    first = simulate(order_rate, **arguments)
    again = simulate(order_rate, **arguments)
    other = simulate(
        order_rate, generator=torch.Generator().manual_seed(1), **arguments
    )

    assert torch.equal(first.expected_backlog, again.expected_backlog)
    assert torch.equal(first.stockout_probability, again.stockout_probability)
    assert not torch.equal(first.expected_backlog, other.expected_backlog)
    # The replications of one run are different systems.
    assert not torch.equal(first.expected_backlog[0], first.expected_backlog[1])
