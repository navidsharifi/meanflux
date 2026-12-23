"""Named instances of the finite-horizon game, shared by the tests and figures.

Each instance is a regime that has broken a solver of mean field games
before, or that sits on a structural boundary of the scheme: the coupled
reference game, a strongly monotone coupling that the plain fixed-point
iteration does not solve, a herding coupling that is not monotone, an
uncoupled control problem, a start in backlog where the kinks of the
order-rate Hamiltonian are active, a point mass, a local coupling of the
density at a moderate and at a large cost and at a point mass, mass at a
reflecting end, transport that dominates diffusion, also on a coarse grid,
and a herding game without demand whose residual has a local minimum at a
kink of the numerical Hamiltonian.
`tests/solvers/test_properties.py` replays them as explicit Hypothesis
examples, so a regression in one of these regimes fails on every run rather
than only when a random draw finds it. A new regime that breaks a solver is added here.
"""

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, TypeVar

import torch

from meanflux import (
    CouplingCost,
    ErgodicProblem,
    FiniteHorizonProblem,
    Grid,
    Hamiltonian,
    LinearQuadraticHamiltonian,
    LocalCouplingCost,
    MeanTargetCouplingCost,
    OrderRateHamiltonian,
    TimeGrid,
)
from meanflux.numerics import midpoint

MEAN_TARGET_GAME: dict[str, Any] = {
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
"""The mean-target game, in the keywords of `linear_quadratic_equilibrium`."""

ERGODIC_MEAN_TARGET_GAME: dict[str, Any] = {
    key: value
    for key, value in MEAN_TARGET_GAME.items()
    if key not in ("initial_mean", "initial_variance")
}
"""The same game without its initial law, in the keywords of
`ergodic_linear_quadratic_equilibrium`."""

SATURATING_TARGET_GAME: dict[str, Any] = {
    "ordering_cost": 1.0,
    "deviation_cost": 0.5,
    "coupling_deviation_cost": 2.0,
    "amplitude": 2.0,
    "steepness": 1.5,
    "demand": 0.3,
    "volatility": 0.8,
}
"""A game with three equilibria, in the keywords of `saturating_target_equilibria`.

The target of the Hamiltonian is left out, since it is the parameter that
the tests move. The game has three equilibria for the targets between the
folds at about -2.76 and 2.76 (`tests.oracles.saturating_target_folds`).
"""


class SaturatingTargetCouplingCost(CouplingCost):
    r"""Coupling cost $\tfrac{\kappa}{2} (x - a \tanh(\gamma \bar m))^2$.

    The mean-target cost of `meanflux.MeanTargetCouplingCost` with a target
    that saturates in the mean $\bar m$ of the density. With the
    `meanflux.LinearQuadraticHamiltonian` the ergodic game has up to three
    equilibria in closed form (`tests.oracles.saturating_target_equilibria`),
    which makes it the test case of solves from a guess. The cell average
    adds $h^2 / 12$ to the squared deviation, as in the mean-target cost.

    Args:
        deviation_cost: Cost $\kappa \ge 0$ of the squared deviation.
        amplitude: Largest target $a$.
        steepness: Slope $\gamma$ of the target at the mean zero, per unit
            of $a$.
        device: Device of the coefficients given as Python numbers.
        dtype: Dtype of the coefficients given as Python numbers.
    """

    deviation_cost: torch.Tensor
    amplitude: torch.Tensor
    steepness: torch.Tensor

    def __init__(
        self,
        deviation_cost: torch.Tensor | float,
        amplitude: torch.Tensor | float,
        steepness: torch.Tensor | float,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Register the coefficients."""
        super().__init__()
        for name, value in (
            ("deviation_cost", deviation_cost),
            ("amplitude", amplitude),
            ("steepness", steepness),
        ):
            self._register_coefficient(name, value, device=device, dtype=dtype)

    def _cell_cost(
        self, points: torch.Tensor, density: torch.Tensor, spacing: float
    ) -> torch.Tensor:
        mean = midpoint(points * density, spacing=spacing).unsqueeze(-1)
        target = self._node("amplitude") * torch.tanh(self._node("steepness") * mean)
        deviation = points - target
        spread = spacing * spacing / 12.0
        return 0.5 * self._node("deviation_cost") * (deviation * deviation + spread)


def saturating_target_problem(
    target: torch.Tensor | float,
    *,
    size: int,
    density_guess: torch.Tensor | None = None,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> ErgodicProblem:
    """Return the ergodic problem of `SATURATING_TARGET_GAME` on $[-8, 8]$.

    Args:
        target: Target of the Hamiltonian, a number or shape `(*batch, 1)`.
        size: Number of grid points.
        density_guess: Guess of the stationary density that the solve
            starts from.
        dtype: Dtype of the problem.
        device: Device of the problem.
    """
    game = SATURATING_TARGET_GAME
    options: dict[str, Any] = {"dtype": dtype, "device": device}
    return ErgodicProblem(
        hamiltonian=LinearQuadraticHamiltonian(
            game["ordering_cost"], game["deviation_cost"], target, **options
        ),
        grid=Grid(lower=-8.0, upper=8.0, size=size),
        demand=game["demand"],
        volatility=game["volatility"],
        coupling_cost=SaturatingTargetCouplingCost(
            game["coupling_deviation_cost"],
            game["amplitude"],
            game["steepness"],
            **options,
        ),
        density_guess=density_guess,
    )


NEWSVENDOR_NODES: dict[str, tuple[float, ...]] = {
    "ordering_cost": (1.0, 1.0, 0.5, 2.0),
    "demand": (0.3, 1.0, 0.6, 0.5),
    "volatility": (0.5, 0.8, 0.6, 0.7),
    "fill_factor": (1.0, 0.5, 0.8, 0.9),
}
"""Four order-rate nodes that differ in everything but the running cost.

Without a coupling cost their stationary stockout probabilities all equal
the newsvendor ratio $h / (h + b)$ (`tests.oracles.newsvendor_stockout_probability`).
"""


def newsvendor_problem(
    cost_pairs: Sequence[tuple[float, float]], *, size: int
) -> ErgodicProblem:
    """Return the ergodic problem of the nodes of `NEWSVENDOR_NODES`.

    The grid $[-8, 10]$ is long enough that the density of every node stays
    away from both reflecting ends for critical ratios up to $3/4$.

    Args:
        cost_pairs: One pair of holding and backlog costs per scenario,
            shared by the four nodes.
        size: Number of grid points.

    Returns:
        The problem of batch shape `(len(cost_pairs),)` and four nodes, in
        float64.
    """
    shape = (len(cost_pairs), len(NEWSVENDOR_NODES["demand"]))
    nodes = {
        key: torch.tensor(values, dtype=torch.float64).expand(shape)
        for key, values in NEWSVENDOR_NODES.items()
    }
    costs = torch.tensor(cost_pairs, dtype=torch.float64)
    holding_cost, backlog_cost = (column[:, None].expand(shape) for column in costs.T)
    return ErgodicProblem(
        hamiltonian=OrderRateHamiltonian(
            nodes["ordering_cost"], holding_cost, backlog_cost
        ),
        grid=Grid(lower=-8.0, upper=10.0, size=size),
        demand=nodes["demand"],
        volatility=nodes["volatility"],
        fill_factor=nodes["fill_factor"],
    )


LOWER = -6.0
"""Lower end of the inventory grid of every instance."""

UPPER = 8.0
"""Upper end of the inventory grid of every instance."""

HamiltonianKind = Literal["linear_quadratic", "order_rate"]
CouplingKind = Literal["local", "mean_target"]

_HAMILTONIANS: dict[str, type[Hamiltonian]] = {
    "linear_quadratic": LinearQuadraticHamiltonian,
    "order_rate": OrderRateHamiltonian,
}


def _coupling_cost(
    coupling: tuple[float, float] | float | None, **options: Any
) -> MeanTargetCouplingCost | LocalCouplingCost | None:
    """Return the coupling cost of an instance, with Python numbers."""
    if coupling is None:
        return None
    if isinstance(coupling, float):
        return LocalCouplingCost(coupling, **options)
    return MeanTargetCouplingCost(*coupling, **options)


@dataclass(frozen=True)
class Instance:
    """A finite-horizon game of one node, given by Python numbers.

    Attributes:
        name: Identifier, used as the pytest parameter id.
        hamiltonian: `"linear_quadratic"` or `"order_rate"`.
        costs: Positional coefficients of the Hamiltonian, `(ordering_cost,
            deviation_cost, target)` or `(ordering_cost, holding_cost,
            backlog_cost)`.
        demand: Demand rate.
        volatility: Volatility of the demand.
        initial_mean: Mean of the normal initial inventory.
        initial_variance: Variance of the normal initial inventory. Zero puts
            all the mass in the cell nearest to `initial_mean`.
        coupling: `(deviation_cost, mean_weight)` of a
            `MeanTargetCouplingCost`, the `congestion_cost` of a
            `LocalCouplingCost`, or `None` for a control problem.
        horizon: Time horizon.
        steps: Number of time steps.
        size: Number of grid points on `[LOWER, UPPER]`.
    """

    name: str
    hamiltonian: HamiltonianKind
    costs: tuple[float, float, float]
    demand: float
    volatility: float
    initial_mean: float
    initial_variance: float
    coupling: tuple[float, float] | float | None = None
    horizon: float = 1.0
    steps: int = 8
    size: int = 41

    @property
    def coupling_kind(self) -> CouplingKind | None:
        """Return the kind of the coupling cost, `None` without one."""
        if self.coupling is None:
            return None
        return "local" if isinstance(self.coupling, float) else "mean_target"

    @property
    def grid(self) -> Grid:
        """Return the inventory grid."""
        return Grid(lower=LOWER, upper=UPPER, size=self.size)

    @property
    def time_grid(self) -> TimeGrid:
        """Return the time grid."""
        return TimeGrid(horizon=self.horizon, steps=self.steps)

    def initial_density(
        self, *, dtype: torch.dtype = torch.float64, device: str = "cpu"
    ) -> torch.Tensor:
        """Return the initial density, of mass one on the grid."""
        grid = self.grid
        points = grid.points(dtype=torch.float64)
        if self.initial_variance == 0.0:
            density = torch.zeros_like(points)
            density[(points - self.initial_mean).abs().argmin()] = 1.0
        else:
            density = torch.exp(
                -0.5 * (points - self.initial_mean) ** 2 / self.initial_variance
            )
        density = density / midpoint(density, spacing=grid.spacing)
        return density.to(dtype=dtype, device=device)

    def problem(
        self,
        *,
        dtype: torch.dtype = torch.float64,
        device: str = "cpu",
        terminal_cost: torch.Tensor | None = None,
    ) -> FiniteHorizonProblem:
        """Return the problem, with Python numbers as coefficients."""
        options: dict[str, Any] = {"dtype": dtype, "device": device}
        return FiniteHorizonProblem(
            hamiltonian=_HAMILTONIANS[self.hamiltonian](*self.costs, **options),
            grid=self.grid,
            time_grid=self.time_grid,
            demand=self.demand,
            volatility=self.volatility,
            initial_density=self.initial_density(dtype=dtype, device=device),
            terminal_cost=terminal_cost,
            coupling_cost=_coupling_cost(self.coupling, **options),
        )

    def ergodic_problem(
        self, *, dtype: torch.dtype = torch.float64, device: str = "cpu"
    ) -> ErgodicProblem:
        """Return the stationary game, without the horizon and initial density."""
        options: dict[str, Any] = {"dtype": dtype, "device": device}
        return ErgodicProblem(
            hamiltonian=_HAMILTONIANS[self.hamiltonian](*self.costs, **options),
            grid=self.grid,
            demand=self.demand,
            volatility=self.volatility,
            coupling_cost=_coupling_cost(self.coupling, **options),
        )


_ProblemT = TypeVar("_ProblemT", FiniteHorizonProblem, ErgodicProblem)


def with_density_guess(problem: _ProblemT, density_guess: torch.Tensor) -> _ProblemT:
    """Return `problem` with `density_guess` as the density its solve starts from.

    The new problem shares every module and tensor of `problem`, so a test
    compares a solve from a guess with the solve of the same data.
    """
    arguments: dict[str, Any] = {
        "hamiltonian": problem.hamiltonian,
        "grid": problem.grid,
        "demand": problem.demand,
        "volatility": problem.volatility,
        "coupling_cost": problem.coupling_cost,
        "fill_factor": problem.fill_factor,
        "network": problem.network,
        "population_weight": problem.population_weight,
        "rationing": problem.rationing,
        "density_guess": density_guess,
    }
    if isinstance(problem, FiniteHorizonProblem):
        return FiniteHorizonProblem(
            time_grid=problem.time_grid,
            initial_density=problem.initial_density,
            terminal_cost=problem.terminal_cost,
            **arguments,
        )
    return ErgodicProblem(**arguments)


def batch_key(instance: Instance) -> tuple[object, ...]:
    """Return what instances must share to be solved as one batch."""
    return (
        instance.hamiltonian,
        instance.size,
        instance.horizon,
        instance.steps,
        instance.coupling_kind,
    )


def batched_problem(
    instances: Sequence[Instance],
    *,
    dtype: torch.dtype = torch.float64,
    device: str = "cpu",
) -> FiniteHorizonProblem:
    """Return one problem with a scenario per instance, batch shape `(B,)`.

    Args:
        instances: Instances with one `batch_key`.
        dtype: Floating-point dtype of the tensors.
        device: Device of the tensors.

    Raises:
        ValueError: If the instances do not share a `batch_key`.
    """
    first = instances[0]
    if any(batch_key(item) != batch_key(first) for item in instances):
        raise ValueError("Instances of one batch must share their batch key.")
    options: dict[str, Any] = {"dtype": dtype, "device": device}

    def column(values: Sequence[float]) -> torch.Tensor:
        return torch.tensor(values, **options).unsqueeze(-1)

    costs = [
        column(values)
        for values in zip(*(item.costs for item in instances), strict=True)
    ]
    couplings = [item.coupling for item in instances]
    local = [value for value in couplings if isinstance(value, float)]
    pairs = [value for value in couplings if isinstance(value, tuple)]
    coupling: CouplingCost | None = None
    if local:
        coupling = LocalCouplingCost(column(local))
    elif pairs:
        coupling = MeanTargetCouplingCost(
            *(column(values) for values in zip(*pairs, strict=True))
        )
    return FiniteHorizonProblem(
        hamiltonian=_HAMILTONIANS[first.hamiltonian](*costs),
        grid=first.grid,
        time_grid=first.time_grid,
        demand=column([item.demand for item in instances]).unsqueeze(-1),
        volatility=column([item.volatility for item in instances]),
        initial_density=torch.stack(
            [item.initial_density(**options) for item in instances]
        ).unsqueeze(-2),
        coupling_cost=coupling,
    )


MEAN_TARGET = Instance(
    name="mean_target",
    hamiltonian="linear_quadratic",
    costs=(
        MEAN_TARGET_GAME["ordering_cost"],
        MEAN_TARGET_GAME["deviation_cost"],
        MEAN_TARGET_GAME["target"],
    ),
    demand=MEAN_TARGET_GAME["demand"],
    volatility=MEAN_TARGET_GAME["volatility"],
    initial_mean=MEAN_TARGET_GAME["initial_mean"],
    initial_variance=MEAN_TARGET_GAME["initial_variance"],
    coupling=(
        MEAN_TARGET_GAME["coupling_deviation_cost"],
        MEAN_TARGET_GAME["mean_weight"],
    ),
)
"""The mean-target game, whose equilibrium has a closed form."""

CONGESTION = Instance(
    name="congestion",
    hamiltonian="order_rate",
    costs=(1.0, 0.5, 4.0),
    demand=0.8,
    volatility=0.5,
    initial_mean=1.0,
    initial_variance=0.25,
    coupling=2.0,
)
"""The order-rate game with a `LocalCouplingCost`, which has no closed form."""

HERDING_WITHOUT_DEMAND = Instance(
    name="herding_without_demand",
    hamiltonian="order_rate",
    costs=(1.0, 1.0, 1.0),
    demand=0.0,
    volatility=1.0,
    initial_mean=0.0,
    initial_variance=0.0,
    coupling=(1.0, 1.0),
    size=11,
)
"""A herding game where Newton's method of `ErgodicSolver` stops at a kink.

Without demand the order rate is zero above the target of the firms, and
the best response to a frozen mean $a$ has a mean $M(a)$ with a kinked local
minimum of $M(a) - a = 0.11$ at $a = 4.3$, short of the equilibrium at
$a = 5.72$. The residual has a local minimum there, and policy iteration
passes it (D194).
"""

UPPER_END = Instance(
    name="upper_end",
    hamiltonian="linear_quadratic",
    costs=(1.0, 0.2, 7.5),
    demand=0.0,
    volatility=0.4,
    initial_mean=7.0,
    initial_variance=0.1,
    coupling=(1.0, 0.5),
)
"""A game whose mass stays at the reflecting upper end of the grid.

There is no demand, and the target of the firms is near the upper end.
"""

INSTANCES = (
    MEAN_TARGET,
    # kappa * theta = -4: monotone, but the plain fixed-point iteration
    # diverges over the horizon 2 and needs damping (D148).
    replace(
        MEAN_TARGET,
        name="anti_herding",
        coupling=(2.0, -2.0),
        horizon=2.0,
        steps=10,
    ),
    # kappa * theta = 2 > 0: the firms herd and the coupling is not monotone.
    replace(MEAN_TARGET, name="herding", coupling=(2.0, 1.0)),
    replace(MEAN_TARGET, name="uncoupled", coupling=None),
    # Most of the mass starts below zero, where the backlog cost and the
    # kink of the order rate at zero momentum are active.
    Instance(
        name="backlog_start",
        hamiltonian="order_rate",
        costs=(1.0, 0.5, 4.0),
        demand=0.8,
        volatility=0.5,
        initial_mean=-1.5,
        initial_variance=0.25,
    ),
    replace(MEAN_TARGET, name="point_mass", initial_variance=0.0),
    UPPER_END,
    # The model of the proposal with a local coupling of the density,
    # strictly monotone, which spreads the firms over inventory levels.
    CONGESTION,
    # A congestion cost four times larger: the plain fixed-point iteration
    # no longer converges, and a relaxation of one half does (D173).
    replace(CONGESTION, name="crowd_averse", coupling=8.0),
    # All the mass in one cell, where the density and so the cost peak.
    replace(MEAN_TARGET, name="crowded_point_mass", coupling=2.0, initial_variance=0.0),
    # Grid Peclet number |b| h / (2 nu) = 35 |b| for a drift b, so the
    # upwind part of the scheme carries the transport.
    Instance(
        name="transport_dominated",
        hamiltonian="order_rate",
        costs=(0.5, 1.0, 3.0),
        demand=1.5,
        volatility=0.1,
        initial_mean=2.0,
        initial_variance=0.3,
    ),
    # Eleven points and a volatility of 0.1, so the grid Peclet number is
    # about 140 |b|. Newton's method on the value and the density together
    # left the nonnegative densities here and stalled, and the stationary
    # density by detailed balance converges in 6 iterations (D186).
    Instance(
        name="coarse_low_volatility",
        hamiltonian="linear_quadratic",
        costs=(0.5, 0.43, -1.52),
        demand=0.0,
        volatility=0.1,
        initial_mean=0.0,
        initial_variance=0.1,
        coupling=(1.81, -1.0),
        size=11,
    ),
    HERDING_WITHOUT_DEMAND,
)
"""Hand-picked regimes, replayed by every property of the solvers."""

BATCHES = tuple(
    group
    for group in (
        tuple(items)
        for _, items in itertools.groupby(
            sorted(INSTANCES, key=lambda item: repr(batch_key(item))),
            key=lambda item: repr(batch_key(item)),
        )
    )
    if len(group) > 1
)
"""Groups of named instances that share a batch key, with two or more each."""
