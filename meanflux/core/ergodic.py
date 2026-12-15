r"""Ergodic mean field game of one node of the supply chain.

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
without a horizon, an initial density or a terminal cost.

On a grid with reflecting ends and $\nu > 0$, the upwind generator moves
from every grid point to each of its neighbours at a rate of at least
$\nu / h^2$, so the Markov chain of the scheme is irreducible and has
exactly one stationary distribution, which is positive (Norris, 1997,
Section 3.5). The stationary density is that
distribution, divided by $h$.

`ErgodicProblem` holds the data of the system and `ErgodicResult` the
discrete solution that a solver returns. Like the finite-horizon problem,
it is a `torch.nn.Module` without `forward`, whose tensors move with one
`problem.to(device)`. Every tensor carries the node dimension $V$, of size
one here. A coefficient per node has shape `(*batch, 1)`, a function on
the grid shape `(*batch, 1, Nx)`, and the ergodic constant shape
`(*batch, 1)`. Leading batch dimensions broadcast.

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
from meanflux.core.convergence import ConvergenceStatus
from meanflux.core.coupling_cost_base import CouplingCost
from meanflux.core.grid import Grid
from meanflux.core.hamiltonian_base import Hamiltonian

__all__ = ["ErgodicProblem", "ErgodicResult"]


class ErgodicProblem(_NodeProblem):
    r"""Ergodic mean field game of one node.

    The data of the system in the module description. The Hamiltonian and
    the coupling cost are submodules and the grid is a plain attribute. The
    demand and the volatility are registered as given, as a parameter when
    they are an `nn.Parameter` and as a buffer otherwise. A demand or a
    volatility given as a Python number becomes a tensor of the dtype and on
    the device of the coefficients of the Hamiltonian. All tensors of the
    problem, those of the Hamiltonian and the coupling cost included, must
    share one floating-point dtype and one device, which are those of a
    solve.

    The always-on checks read metadata only. With `validate=True` the
    values are checked as well, which synchronises the device with the
    host.

    Args:
        hamiltonian: Hamiltonian of the firm, with coefficients of shape
            `(*batch, 1)` or scalars.
        grid: Grid of the inventory, with reflecting ends.
        demand: Demand rate $D \ge 0$, shape `(*batch, 1)` or a scalar.
        volatility: Volatility $\sigma > 0$ of the inventory, shape
            `(*batch, 1)` or a scalar. Without diffusion the stationary
            density need not be unique.
        coupling_cost: Coupling cost $f(x, m)$ of the firm and the density
            of its peers, with coefficients of shape `(*batch, 1)` or
            scalars. Defaults to `None`, no coupling.
        validate: Check that the demand is finite and nonnegative and the
            volatility finite and positive.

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
        >>> problem.batch_shape
        torch.Size([2])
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
            dtype=coefficient_dtypes(hamiltonian)[1],
            device=coefficient_device(hamiltonian),
        )
        self._check(validate)

    def _check_values(self, tensors: Mapping[str, torch.Tensor]) -> None:
        """Check that the demand is nonnegative and the volatility positive.

        Raises:
            ValueError: If a value is out of range or not finite.
        """
        check_values(tensors, positive=("volatility",), nonnegative=("demand",))


@dataclass(frozen=True)
class ErgodicResult:
    r"""Discrete solution of an `ErgodicProblem`.

    Index $i$ along the last dimension is the grid point $x_i$.

    Attributes:
        value: Relative value function $u$, shape `(*batch, 1, Nx)`, with
            $h \sum_i u_i = 0$.
        density: Stationary density $m$ of the inventory, of the same shape,
            of mass $h \sum_i m_i = 1$.
        order_rate: Optimal order rate $q^*$ of a firm, of the same shape.
        ergodic_constant: Long-run average cost $\lambda$ of a firm, shape
            `(*batch, 1)`.
        status: Convergence of the solve, one entry per scenario of the
            batch shape.
    """

    value: torch.Tensor
    density: torch.Tensor
    order_rate: torch.Tensor
    ergodic_constant: torch.Tensor
    status: ConvergenceStatus
