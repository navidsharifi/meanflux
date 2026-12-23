r"""Ergodic mean field game of the nodes of a supply chain.

Over a long horizon the firms of a node settle into a stationary regime.
With the Hamiltonian $H$ of the firm (see `meanflux.core.Hamiltonian`), the
coupling cost $f$ of `meanflux.core.CouplingCost` and $\nu = \sigma^2 / 2$,
the regime is the triple of the value function $u$, the stationary density
$m$ of the inventory and the ergodic constant $\lambda$ that solves the
ergodic system of Lasry and Lions (2007)

$$
\begin{aligned}
\lambda - \nu \, u'' + H(x, u') &= f(x, m) , \\
-\nu \, m'' - \big( m \, \partial_p H(x, u') \big)' &= 0 ,
\qquad \int m \, dx = 1 , \quad \int u \, dx = 0 .
\end{aligned}
$$

The constant $\lambda$ is the long-run average cost per unit of time of a
firm, and $u$ is the relative value, the extra cost of starting from $x$,
defined up to an additive constant that the last condition fixes. The
dynamics and the costs are those of `meanflux.core.FiniteHorizonProblem`,
without a horizon, an initial density or a terminal cost, and with a
demand and a fill factor that do not change in time.

On a grid with reflecting ends and $\nu > 0$, the upwind generator moves
from every grid point to each of its neighbours at a rate of at least
$\nu / h^2$, so the Markov chain of the scheme is irreducible and has
exactly one stationary distribution, which is positive (Norris, 1997,
Section 3.5). The stationary density is that
distribution, divided by $h$.

`ErgodicProblem` holds the data of the system and `ErgodicResult` the
discrete solution that a solver returns. Like the finite-horizon problem,
it is a `torch.nn.Module` without `forward`, whose tensors move with one
`problem.to(device)`. Every tensor carries the node dimension $V$. A
coefficient per node has shape `(*batch, V)`, a function on the grid shape
`(*batch, V, Nx)`, and the ergodic constant shape `(*batch, V)`. Leading
batch dimensions broadcast.

The nodes may carry a `meanflux.SupplyNetwork`. Without one they are
independent games solved side by side, with the demand and the fill factor
given. With one, the given demand and fill factor are the exogenous parts
of those of each node, and the nodes are solved together.

References:
    J.-M. Lasry and P.-L. Lions (2007). Mean field games. *Japanese Journal
    of Mathematics*, 2(1), 229-260.

    J. R. Norris (1997). *Markov Chains*. Cambridge University Press.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from meanflux.core._coefficients import (
    check_values,
    coefficient_device,
    coefficient_dtypes,
)
from meanflux.core._node_problem import _NodeProblem
from meanflux.core._truncation import relative_boundary_density
from meanflux.core.convergence import ConvergenceStatus
from meanflux.core.coupling_cost_base import CouplingCost
from meanflux.core.grid import Grid
from meanflux.core.hamiltonian_base import Hamiltonian
from meanflux.core.network import SupplyNetwork

__all__ = ["ErgodicProblem", "ErgodicResult"]


class ErgodicProblem(_NodeProblem):
    r"""Ergodic mean field game of the nodes of a supply chain.

    The data of the system in the module description. The Hamiltonian, the
    coupling cost and the network are submodules and the grid is a plain
    attribute. The demand, the volatility, the fill factor, the population
    weight and the guess of the density are registered as given, as a
    parameter when they are an `nn.Parameter` and as a buffer otherwise. A
    coefficient given as a Python number becomes a tensor of the dtype and
    on the device of the coefficients of the Hamiltonian. The number of
    nodes `V` is that of the network, or without one the size of the node
    dimension of the coefficients, and one when all of them are scalars.
    All tensors of the problem, those of the Hamiltonian and the coupling
    cost included, must share one floating-point dtype and one device,
    which are those of a solve.

    The always-on checks read metadata only. With `validate=True` the
    values are checked as well, which synchronises the device with the
    host.

    Args:
        hamiltonian: Hamiltonian of the firm, with coefficients of shape
            `(*batch, V)` or scalars.
        grid: Grid of the inventory, with reflecting ends.
        demand: Demand rate $D \ge 0$, shape `(*batch, V)` or a scalar.
        volatility: Volatility $\sigma > 0$ of the inventory, shape
            `(*batch, V)` or a scalar. Without diffusion the stationary
            density need not be unique.
        coupling_cost: Coupling cost $f(x, m)$ of the firm and the density
            of its peers, with coefficients of shape `(*batch, V)` or
            scalars. Defaults to `None`, no coupling.
        fill_factor: Fill factor $\varphi \in [0, 1]$, shape `(*batch, V)`
            or a scalar. Defaults to 1, no rationing.
        network: Supply network of the nodes, on the device of the
            coefficients of the Hamiltonian. Defaults to `None`,
            independent nodes.
        population_weight: Mass $\kappa_v > 0$ of the firms at each node per
            unit mass of firms at its supplier, shape `(*batch, V)` or a
            scalar. Defaults to 1.
        rationing: Whether, in a network, the stockouts of a supplier lower
            the fill factor of its customers. Ignored without a network.
            Defaults to `True`.
        density_guess: Guess of the stationary density, shape
            `(*batch, V, Nx)` or `(Nx,)`, which a solver starts from. The
            `density` of an `ErgodicResult` of a nearby problem is a warm
            start. Defaults to `None`, and a solver then starts from the
            uniform density.
        validate: Check that the demand is finite and nonnegative, the
            volatility and the population weight finite and positive, that
            the fill factor lies in $[0, 1]$, and that the guess of the
            density is finite, nonnegative and of mass one within the
            square root of the machine epsilon of its dtype.

    Raises:
        TypeError: If an argument has the wrong type, or the tensors are
            not real floating-point tensors of one dtype.
        ValueError: If the tensors are on different devices, a shape does
            not match the node dimension, the batch shapes do not
            broadcast, a Python number is not finite, or, with `validate`,
            a value is out of range.

    Example:
        Two volatilities of the demand, solved as one batch.

        >>> import torch
        >>> from meanflux import ErgodicProblem, Grid, OrderRateHamiltonian
        >>> problem = ErgodicProblem(
        ...     hamiltonian=OrderRateHamiltonian(1.0, 0.1, 1.0, dtype=torch.float64),
        ...     grid=Grid(lower=-10.0, upper=30.0, size=401),
        ...     demand=2.0,
        ...     volatility=torch.tensor([[0.5], [1.0]], dtype=torch.float64),
        ...     validate=True,
        ... )
        >>> problem.batch_shape, problem.num_nodes
        (torch.Size([2]), 1)
        >>> problem.demand.dtype
        torch.float64
    """

    def __init__(
        self,
        *,
        hamiltonian: Hamiltonian,
        grid: Grid,
        demand: torch.Tensor | float,
        volatility: torch.Tensor | float,
        coupling_cost: CouplingCost | None = None,
        fill_factor: torch.Tensor | float = 1.0,
        network: SupplyNetwork | None = None,
        population_weight: torch.Tensor | float = 1.0,
        rationing: bool = True,
        density_guess: torch.Tensor | None = None,
        validate: bool = False,
    ) -> None:
        """Register the data of the problem and check it."""
        if not isinstance(hamiltonian, Hamiltonian):
            raise TypeError(
                "Expected hamiltonian to be a Hamiltonian, "
                f"got {type(hamiltonian).__name__}."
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
            dtype=coefficient_dtypes(hamiltonian)[1],
            device=coefficient_device(hamiltonian),
        )
        self._register_density_guess(density_guess)
        self._check(validate)

    def _independent_nodes(self) -> "ErgodicProblem":
        """Return the problem of the same nodes without the network.

        It shares every module and tensor of this problem. A scalar demand
        is broadcast to the `V` nodes, a view, so that the problem keeps `V`
        nodes. A solver of the network solves each of its levels with it
        under `torch.func.functional_call`, with the tensors of
        `_node_tensors` and the demand and fill factor of the level. The
        guess of the density stays, so the level solves start from it.
        """
        demand = self.demand
        if demand.dim() == 0:
            demand = demand.expand(self.num_nodes)
        return ErgodicProblem(
            hamiltonian=self.hamiltonian,
            grid=self.grid,
            demand=demand,
            volatility=self.volatility,
            coupling_cost=self.coupling_cost,
            fill_factor=self.fill_factor,
            population_weight=self.population_weight,
            density_guess=self.density_guess,
        )

    def _check_values(self, tensors: Mapping[str, torch.Tensor]) -> None:
        """Check the values, with a positive volatility.

        Raises:
            ValueError: If a value is out of range or not finite.
        """
        check_values(
            tensors,
            positive=("volatility", "population_weight"),
            nonnegative=("demand",),
            unit_interval=("fill_factor",),
        )


@dataclass(frozen=True)
class ErgodicResult:
    r"""Discrete solution of an `ErgodicProblem`.

    Index $i$ along the last dimension is the grid point $x_i$.

    Attributes:
        value: Relative value function $u$, shape `(*batch, V, Nx)`, with
            $h \sum_i u_i = 0$ at every node.
        density: Stationary density $m$ of the inventory, of the same shape,
            of mass $h \sum_i m_i = 1$ at every node.
        order_rate: Optimal order rate $q^*$ of a firm, of the same shape.
        ergodic_constant: Long-run average cost $\lambda$ of a firm, shape
            `(*batch, V)`.
        status: Convergence of the solve, one entry per scenario of the
            batch shape.
    """

    value: torch.Tensor
    density: torch.Tensor
    order_rate: torch.Tensor
    ergodic_constant: torch.Tensor
    status: ConvergenceStatus

    def relative_boundary_density(self) -> torch.Tensor:
        r"""Return the density at both ends of the grid relative to its largest value.

        Both ends of the grid reflect, so a density that the grid truncates
        keeps its mass at an end instead of losing it. The ratios
        $m_0 / \max_i m_i$ and $m_{N_x - 1} / \max_i m_i$ do not depend on
        the grid spacing. They are 1 when the mass piles up at an end, as
        for a node whose ordering at the demand costs more than the largest
        backlog on the grid, whose stockout probability is then 1. A
        density that decays inside the grid gives ratios many orders of
        magnitude smaller. The computation reads no value on the host.

        Returns:
            The ratios at the lower and the upper end, shape
            `(*batch, V, 2)`, in the dtype of the density.

        Example:
            A uniform density reaches its largest value at both ends.

            >>> import torch
            >>> from meanflux import ErgodicResult
            >>> from meanflux.core import ConvergenceStatus
            >>> density = torch.tensor([[0.25, 0.25, 0.25, 0.25, 0.25]])
            >>> result = ErgodicResult(
            ...     value=torch.zeros(1, 5),
            ...     density=density,
            ...     order_rate=torch.zeros(1, 5),
            ...     ergodic_constant=torch.zeros(1),
            ...     status=ConvergenceStatus.start(torch.zeros(1), tol=1.0),
            ... )
            >>> result.relative_boundary_density()
            tensor([[1., 1.]])
        """
        return relative_boundary_density(self.density)
