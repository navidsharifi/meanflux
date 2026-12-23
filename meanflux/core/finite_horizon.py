r"""Finite-horizon mean field game of the nodes of a supply chain.

At every node a continuum of identical firms holds inventory, and a firm
that orders at the rate $q_t$ sees its inventory move as

$$
dX_t = (\varphi(t) \, q_t - D(t)) \, dt + \sigma \, dW_t ,
$$

where $D$ is the demand rate, $\varphi \in [0, 1]$ the fill factor, the
fraction of orders that the supplier fills, and $\sigma$ the volatility. With the
Hamiltonian $H$ of the firm (see `meanflux.core.Hamiltonian`) and
$\nu = \sigma^2 / 2$, the equilibrium on $[0, T]$ is the pair of the value
function $u$ and the density $m$ of the inventory that solves the system of
Lasry and Lions (2007)

$$
\begin{aligned}
-\partial_t u - \nu \, \partial_{xx} u + H(x, \partial_x u)
&= f\big(x, m(t)\big) ,
& u(T, x) &= g(x) , \\
\partial_t m - \nu \, \partial_{xx} m
- \partial_x \big( m \, \partial_p H(x, \partial_x u) \big) &= 0 ,
& m(0, x) &= m^0(x) ,
\end{aligned}
$$

with the terminal cost $g$, the initial density $m^0$ and the coupling
cost $f$ of `meanflux.core.CouplingCost`, zero when the problem has none.
The Hamilton-Jacobi-Bellman equation runs backward in time and the
Fokker-Planck equation forward, under the optimal drift
$-\partial_p H$. The coupling cost is the only way the density of one node
enters its own problem. Without it the two equations decouple, and in a
network the density also acts through the couplings between the tiers.

`FiniteHorizonProblem` holds the data of the system and
`FiniteHorizonResult` the discrete solution that a solver returns. The
problem is a `torch.nn.Module` without `forward`, like
`meanflux.core.SupplyNetwork`. It holds tensors, so one `problem.to(device)`
moves the Hamiltonian and every coefficient, and `problem.parameters()` is
the set that a calibration optimises. The residual of the discrete system
needs the operators of `meanflux.numerics`, so it lives with the scheme.

Every tensor carries the node dimension $V$ ahead of the grid. A
coefficient per node has shape `(*batch, V)`, a path in time
`(*batch, V, 1)` when it is constant or `(*batch, V, Nt + 1)` with one
value per time point, a function on the grid `(*batch, V, Nx)`, and a
trajectory `(*batch, V, Nt + 1, Nx)`. Leading batch dimensions broadcast.
The demand and the fill factor are paths. The implicit step from $t_n$ to
$t_{n+1}$ uses their values at $t_n$, the time of the value function $u^n$
that the step solves for, so their last point enters only the order rate
of the result at $T$.

The nodes may carry a `meanflux.SupplyNetwork`. Without one they are
independent games solved side by side, with the demand and the fill factor
given. With one, the given demand and fill factor are the exogenous parts
of those of each node, and the nodes are solved together.

References:
    J.-M. Lasry and P.-L. Lions (2007). Mean field games. *Japanese Journal
    of Mathematics*, 2(1), 229-260.

    Y. Achdou and I. Capuzzo-Dolcetta (2010). Mean field games: numerical
    methods. *SIAM Journal on Numerical Analysis*, 48(3), 1136-1162.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from meanflux.core._coefficients import check_values, register_coefficient
from meanflux.core._node_problem import _NodeProblem
from meanflux.core._truncation import relative_boundary_density
from meanflux.core.convergence import ConvergenceStatus
from meanflux.core.coupling_cost_base import CouplingCost
from meanflux.core.grid import Grid, TimeGrid
from meanflux.core.hamiltonian_base import Hamiltonian
from meanflux.core.network import SupplyNetwork

__all__ = ["FiniteHorizonProblem", "FiniteHorizonResult"]


class FiniteHorizonProblem(_NodeProblem):
    r"""Mean field game of the nodes of a supply chain on the time interval $[0, T]$.

    The data of the system in the module description. The Hamiltonian, the
    coupling cost and the network are submodules and the grids are plain
    attributes. The demand, the fill factor, the volatility, the population
    weight, the initial density, the terminal cost and the guess of the
    density are registered as given, as a parameter when they are an
    `nn.Parameter` and as a buffer otherwise. A coefficient given as a
    Python number becomes a tensor of the dtype and on the device of
    `initial_density`. The number of nodes `V` is that of the network, or
    without one the size of the node dimension of `initial_density`. All
    tensors of the problem, those of the Hamiltonian included, must share one
    floating-point dtype and one device, which are those of a solve. The
    coupling cost is included.

    The always-on checks read metadata only. With `validate=True` the
    values are checked as well, which synchronises the device with the
    host.

    Args:
        hamiltonian: Hamiltonian of the firm, with coefficients of shape
            `(*batch, V)` or scalars.
        grid: Grid of the inventory, with reflecting ends.
        time_grid: Grid of the time interval $[0, T]$.
        demand: Demand rate $D \ge 0$, a path of shape `(*batch, V, 1)` or
            `(*batch, V, Nt + 1)`, or a scalar.
        volatility: Volatility $\sigma \ge 0$ of the inventory, shape
            `(*batch, V)` or a scalar.
        initial_density: Density $m^0$ of the inventory at the grid points,
            shape `(*batch, V, Nx)` or `(Nx,)`, nonnegative and of mass
            $h \sum_i m^0_i = 1$, the mass that the upwind Fokker-Planck
            step conserves.
        terminal_cost: Terminal cost $g$ at the grid points, of the shape
            of `initial_density`. Defaults to zero.
        coupling_cost: Coupling cost $f(x, m)$ of the firm and the density
            of its peers, with coefficients of shape `(*batch, V)` or
            scalars. Defaults to `None`, no coupling.
        fill_factor: Fill factor $\varphi \in [0, 1]$, a path like
            `demand`. Defaults to 1, no rationing.
        network: Supply network of the nodes, on the device of
            `initial_density`. Defaults to `None`, independent nodes.
        population_weight: Mass $\kappa_v > 0$ of the firms at each node per
            unit mass of firms at its supplier, shape `(*batch, V)` or a
            scalar. Defaults to 1.
        rationing: Whether, in a network, the stockouts of a supplier lower
            the fill factor of its customers. Ignored without a network.
            Defaults to `True`.
        density_guess: Guess of the density of the equilibrium at every
            time point, shape `(*batch, V, Nt + 1, Nx)`, which a solver
            starts from. Its first time point is not read, since the
            density at $t_0$ is `initial_density`. The `density` of a
            `FiniteHorizonResult` of a nearby problem is a warm start.
            Defaults to `None`, and a solver then starts from the initial
            density held at every time point.
        validate: Check that the demand, the volatility and the population
            weight are finite and nonnegative (the weight positive), that
            the fill factor lies in $[0, 1]$, that the initial density is
            finite, nonnegative and of mass one within the square root of
            the machine epsilon of its dtype, that the terminal cost is
            finite, and that the guess of the density is finite,
            nonnegative and of mass one at every time point.

    Raises:
        TypeError: If an argument has the wrong type, or the tensors are
            not real floating-point tensors of one dtype.
        ValueError: If the tensors are on different devices, a shape does
            not match the node dimension or the grid, the batch shapes do
            not broadcast, a Python number is not finite, or, with
            `validate`, a value is out of range.

    Example:
        A normal initial inventory around 5 units, on a grid from -10 to 30.

        >>> import torch
        >>> from meanflux import (
        ...     FiniteHorizonProblem, Grid, OrderRateHamiltonian, TimeGrid
        ... )
        >>> grid = Grid(lower=-10.0, upper=30.0, size=401)
        >>> points = grid.points(dtype=torch.float64)
        >>> density = torch.exp(-0.5 * (points - 5.0) ** 2)
        >>> density = density / (grid.spacing * density.sum())
        >>> problem = FiniteHorizonProblem(
        ...     hamiltonian=OrderRateHamiltonian(1.0, 0.1, 1.0, dtype=torch.float64),
        ...     grid=grid,
        ...     time_grid=TimeGrid(horizon=4.0, steps=400),
        ...     demand=2.0,
        ...     volatility=torch.tensor([[0.5], [1.0]], dtype=torch.float64),
        ...     initial_density=density,
        ...     validate=True,
        ... )
        >>> problem.batch_shape
        torch.Size([2])
        >>> problem.terminal_cost.shape
        torch.Size([401])
    """

    initial_density: torch.Tensor
    terminal_cost: torch.Tensor

    def __init__(
        self,
        *,
        hamiltonian: Hamiltonian,
        grid: Grid,
        time_grid: TimeGrid,
        demand: torch.Tensor | float,
        volatility: torch.Tensor | float,
        initial_density: torch.Tensor,
        terminal_cost: torch.Tensor | None = None,
        coupling_cost: CouplingCost | None = None,
        fill_factor: torch.Tensor | float = 1.0,
        network: SupplyNetwork | None = None,
        population_weight: torch.Tensor | float = 1.0,
        rationing: bool = True,
        density_guess: torch.Tensor | None = None,
        validate: bool = False,
    ) -> None:
        """Register the data of the problem and check it."""
        for name, value, kind in (
            ("time_grid", time_grid, TimeGrid),
            ("initial_density", initial_density, torch.Tensor),
        ):
            if not isinstance(value, kind):
                raise TypeError(
                    f"Expected {name} to be a {kind.__name__}, "
                    f"got {type(value).__name__}."
                )
        if terminal_cost is not None and not isinstance(terminal_cost, torch.Tensor):
            raise TypeError(
                "Expected terminal_cost to be a Tensor or None, "
                f"got {type(terminal_cost).__name__}."
            )
        super().__init__(
            hamiltonian=hamiltonian,
            grid=grid,
            demand=demand,
            volatility=volatility,
            coupling_cost=coupling_cost,
            fill_factor=fill_factor,
            network=network,
            population_weight=population_weight,
            rationing=rationing,
            dtype=initial_density.dtype,
            device=initial_density.device,
        )
        if terminal_cost is None:
            terminal_cost = torch.zeros(
                grid.size, dtype=initial_density.dtype, device=initial_density.device
            )
        self.time_grid = time_grid
        for name, function in (
            ("initial_density", initial_density),
            ("terminal_cost", terminal_cost),
        ):
            register_coefficient(
                self,
                name,
                function,
                device=initial_density.device,
                dtype=initial_density.dtype,
            )
        self._register_density_guess(density_guess)
        self._check(validate)

    def extra_repr(self) -> str:
        """Show the grids, and with a network whether it rations."""
        grids = f"grid={self.grid!r}, time_grid={self.time_grid!r}"
        if self.network is None:
            return grids
        return f"{grids}, rationing={self.rationing}"

    def _independent_nodes(self) -> "FiniteHorizonProblem":
        """Return the problem of the same nodes without the network.

        It shares every module and tensor of this problem. An initial
        density without a node dimension is broadcast to the `V` nodes, a
        view, so that the problem keeps `V` nodes. A solver of the network
        solves each of its levels with it under `torch.func.functional_call`,
        with the tensors of `_node_tensors` and the demand and fill factor
        of the level. The guess of the density stays, so the level solves
        start from it.
        """
        density = self.initial_density
        if density.dim() == 1:
            density = density.expand(self.num_nodes, self.grid.size)
        return FiniteHorizonProblem(
            hamiltonian=self.hamiltonian,
            grid=self.grid,
            time_grid=self.time_grid,
            demand=self.demand,
            volatility=self.volatility,
            initial_density=density,
            terminal_cost=self.terminal_cost,
            coupling_cost=self.coupling_cost,
            fill_factor=self.fill_factor,
            population_weight=self.population_weight,
            density_guess=self.density_guess,
        )

    def _num_independent_nodes(self) -> int:
        """Return the size of the node dimension of the initial density."""
        density = self.initial_density
        return density.shape[-2] if density.dim() > 1 else 1

    def _paths(self) -> dict[str, torch.Tensor]:
        """Return the demand and the fill factor, paths in time."""
        return {"demand": self.demand, "fill_factor": self.fill_factor}

    def _path_lengths(self) -> tuple[int, ...]:
        """Return 1 for a constant path and `Nt + 1` for one value per time point."""
        return (1, self.time_grid.size)

    def _on_grid(self) -> dict[str, torch.Tensor]:
        """Return the functions on the grid."""
        return {
            "initial_density": self.initial_density,
            "terminal_cost": self.terminal_cost,
        }

    def _trajectories(self) -> dict[str, torch.Tensor]:
        """Return the guess of the density, the one trajectory of the problem."""
        return self._guess()

    def _num_time_points(self) -> int:
        """Return the number of time points `Nt + 1`."""
        return self.time_grid.size

    def _check_values(self, tensors: Mapping[str, torch.Tensor]) -> None:
        """Check the values and the mass of the initial density.

        Raises:
            ValueError: If a value is out of range or the initial density is
                not of mass one.
        """
        super()._check_values(tensors)
        check_values(tensors, finite=("terminal_cost",))
        self._check_densities({"initial_density": self.initial_density})


@dataclass(frozen=True)
class FiniteHorizonResult:
    r"""Discrete equilibrium of a `FiniteHorizonProblem`.

    Index $n$ along the time dimension is the time point $t_n$ of the time
    grid, and index $i$ along the last dimension the grid point $x_i$.

    Attributes:
        value: Value function $u$, shape `(*batch, V, Nt + 1, Nx)`.
        density: Density $m$ of the inventory, of the same shape, of mass
            one at every time point.
        order_rate: Optimal order rate $q^*$ of a firm, of the same shape.
        status: Convergence of the solve, one entry per scenario of the
            batch shape.
    """

    value: torch.Tensor
    density: torch.Tensor
    order_rate: torch.Tensor
    status: ConvergenceStatus

    def relative_boundary_density(self) -> torch.Tensor:
        r"""Return the density at both ends of the grid relative to its largest value.

        Both ends of the grid reflect, so a density that the grid truncates
        keeps its mass at an end instead of losing it. At every time point
        the ratios $m^n_0 / \max_i m^n_i$ and
        $m^n_{N_x - 1} / \max_i m^n_i$ do not depend on the grid spacing.
        They are 1 when the mass piles up at an end, and many orders of
        magnitude smaller while the density decays inside the grid. The
        largest ratio over the time points tells whether the grid truncates
        the trajectory, the first time point included, where the density is
        the initial one of the problem. The computation reads no value on
        the host.

        Returns:
            The ratios at the lower and the upper end at every time point,
            shape `(*batch, V, Nt + 1, 2)`, in the dtype of the density.

        Example:
            A density that moves from the middle of the grid to its upper
            end over two time steps.

            >>> import torch
            >>> from meanflux import FiniteHorizonResult
            >>> from meanflux.core import ConvergenceStatus
            >>> density = torch.tensor(
            ...     [[[0.0, 1.0, 2.0, 1.0, 0.0],
            ...       [0.0, 0.0, 1.0, 2.0, 1.0],
            ...       [0.0, 0.0, 0.0, 2.0, 2.0]]]
            ... )
            >>> result = FiniteHorizonResult(
            ...     value=torch.zeros(1, 3, 5),
            ...     density=density,
            ...     order_rate=torch.zeros(1, 3, 5),
            ...     status=ConvergenceStatus.start(torch.zeros(()), tol=1.0),
            ... )
            >>> result.relative_boundary_density()
            tensor([[[0.0000, 0.0000],
                     [0.0000, 0.5000],
                     [0.0000, 1.0000]]])
        """
        return relative_boundary_density(self.density)
