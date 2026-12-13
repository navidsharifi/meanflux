r"""Finite-horizon mean field game of one node of the supply chain.

A continuum of identical firms holds inventory, and a firm that orders at
the rate $q_t$ sees its inventory move as

$$
dX_t = (q_t - D) \, dt + \sigma \, dW_t ,
$$

where $D$ is the demand rate and $\sigma$ the volatility. With the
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

Every tensor carries the node dimension $V$, of size one here, ahead of the
grid. A coefficient per node has shape `(*batch, 1)`, a function on the
grid shape `(*batch, 1, Nx)`, and a trajectory shape
`(*batch, 1, Nt + 1, Nx)`. Leading batch dimensions broadcast.

References:
    J.-M. Lasry and P.-L. Lions (2007). Mean field games. *Japanese Journal
    of Mathematics*, 2(1), 229-260.

    Y. Achdou and I. Capuzzo-Dolcetta (2010). Mean field games: numerical
    methods. *SIAM Journal on Numerical Analysis*, 48(3), 1136-1162.
"""

import itertools
import math
from dataclasses import dataclass

import torch
from torch import nn

from meanflux.core._coefficients import (
    check_dtype_and_device,
    check_values,
    register_coefficient,
)
from meanflux.core.convergence import ConvergenceStatus
from meanflux.core.coupling_cost_base import CouplingCost
from meanflux.core.grid import Grid, TimeGrid
from meanflux.core.hamiltonian_base import Hamiltonian
from meanflux.core.precision import working_dtype

__all__ = ["FiniteHorizonProblem", "FiniteHorizonResult"]

_NUM_NODES = 1


class FiniteHorizonProblem(nn.Module):
    r"""Mean field game of one node on the time interval $[0, T]$.

    The data of the system in the module description. The Hamiltonian and
    the coupling cost are submodules and the grids are plain attributes. The demand, the
    volatility, the initial density and the terminal cost are registered as
    given, as a parameter when they are an `nn.Parameter` and as a buffer
    otherwise. A demand or a volatility given as a Python number becomes a
    tensor of the dtype and on the device of `initial_density`. All tensors
    of the problem, those of the Hamiltonian included, must share one
    floating-point dtype and one device, which are those of a solve. The
    coupling cost is included.

    The always-on checks read metadata only. With `validate=True` the
    values are checked as well, which synchronises the device with the
    host.

    Args:
        hamiltonian: Hamiltonian of the firm, with coefficients of shape
            `(*batch, 1)` or scalars.
        grid: Grid of the inventory, with reflecting ends.
        time_grid: Grid of the time interval $[0, T]$.
        demand: Demand rate $D \ge 0$, shape `(*batch, 1)` or a scalar.
        volatility: Volatility $\sigma \ge 0$ of the inventory, shape
            `(*batch, 1)` or a scalar.
        initial_density: Density $m^0$ of the inventory at the grid points,
            shape `(*batch, 1, Nx)` or `(Nx,)`, nonnegative and of mass
            $h \sum_i m^0_i = 1$, the mass that the upwind Fokker-Planck
            step conserves.
        terminal_cost: Terminal cost $g$ at the grid points, of the shape
            of `initial_density`. Defaults to zero.
        coupling_cost: Coupling cost $f(x, m)$ of the firm and the density
            of its peers, with coefficients of shape `(*batch, 1)` or
            scalars. Defaults to `None`, no coupling.
        validate: Check that the demand and the volatility are finite and
            nonnegative, that the initial density is finite, nonnegative and
            of mass one within the square root of the machine epsilon of its
            dtype, and that the terminal cost is finite.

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

    demand: torch.Tensor
    volatility: torch.Tensor
    initial_density: torch.Tensor
    terminal_cost: torch.Tensor
    coupling_cost: CouplingCost | None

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
        validate: bool = False,
    ) -> None:
        """Register the data of the problem and check it."""
        super().__init__()
        for name, value, kind in (
            ("hamiltonian", hamiltonian, Hamiltonian),
            ("grid", grid, Grid),
            ("time_grid", time_grid, TimeGrid),
            ("initial_density", initial_density, torch.Tensor),
        ):
            if not isinstance(value, kind):
                raise TypeError(
                    f"Expected {name} to be a {kind.__name__}, "
                    f"got {type(value).__name__}."
                )
        if terminal_cost is None:
            terminal_cost = torch.zeros(
                grid.size, dtype=initial_density.dtype, device=initial_density.device
            )
        elif not isinstance(terminal_cost, torch.Tensor):
            raise TypeError(
                "Expected terminal_cost to be a Tensor or None, "
                f"got {type(terminal_cost).__name__}."
            )
        if coupling_cost is not None and not isinstance(coupling_cost, CouplingCost):
            raise TypeError(
                "Expected coupling_cost to be a CouplingCost or None, "
                f"got {type(coupling_cost).__name__}."
            )
        self.hamiltonian = hamiltonian
        self.coupling_cost = coupling_cost
        self.grid = grid
        self.time_grid = time_grid
        for name, coefficient in (
            ("demand", demand),
            ("volatility", volatility),
            ("initial_density", initial_density),
            ("terminal_cost", terminal_cost),
        ):
            register_coefficient(
                self,
                name,
                coefficient,
                device=initial_density.device,
                dtype=initial_density.dtype,
            )
        self._check(validate)

    @property
    def batch_shape(self) -> torch.Size:
        """Broadcast batch shape of the tensors, the batch shape of a solve."""
        return torch.Size(torch.broadcast_shapes(*self._batch_shapes().values()))

    def _batch_shapes(self) -> dict[str, torch.Size]:
        """Return the batch shape of every tensor, without the node and grid.

        The keys are the names of `named_parameters` and `named_buffers`.
        """
        return {
            **{name: tensor.shape[:-1] for name, tensor in self._per_node().items()},
            **{name: tensor.shape[:-2] for name, tensor in self._on_grid().items()},
        }

    def _scenario_tensors(self) -> dict[str, torch.Tensor]:
        """Return every batched tensor with its batch flattened to one dimension.

        Each tensor with a batch shape is broadcast to `batch_shape`, which
        is flattened to a leading dimension of `batch_shape.numel()`
        scenarios, so that a slice of that dimension selects scenarios. The
        keys are those of `named_parameters` and `named_buffers`, the form
        that `torch.func.functional_call` takes. Tensors without a batch
        shape broadcast against any selection and are left out. A tensor
        that broadcasts over part of the batch is copied, which costs at
        most one function on the grid per scenario.
        """
        batch_shape = self.batch_shape
        tensors = self._per_node() | self._on_grid()
        flattened = {}
        for name, shape in self._batch_shapes().items():
            if not shape:
                continue
            event = tensors[name].shape[len(shape) :]
            flattened[name] = (
                tensors[name]
                .expand(*batch_shape, *event)
                .reshape(batch_shape.numel(), *event)
            )
        return flattened

    def extra_repr(self) -> str:
        """Show the grids, which are plain attributes."""
        return f"grid={self.grid!r}, time_grid={self.time_grid!r}"

    def _per_node(self) -> dict[str, torch.Tensor]:
        """Return the coefficients per node, those of the submodules included."""
        tensors = {"demand": self.demand, "volatility": self.volatility}
        for prefix, module in self.named_children():
            for name, tensor in itertools.chain(
                module.named_parameters(), module.named_buffers()
            ):
                tensors[f"{prefix}.{name}"] = tensor
        return tensors

    def _on_grid(self) -> dict[str, torch.Tensor]:
        """Return the functions on the grid."""
        return {
            "initial_density": self.initial_density,
            "terminal_cost": self.terminal_cost,
        }

    def _check(self, validate: bool) -> None:
        """Check dtypes, devices and shapes, and the values if `validate`."""
        per_node, on_grid = self._per_node(), self._on_grid()
        check_dtype_and_device(per_node | on_grid)
        for name, tensor in per_node.items():
            if tensor.dim() > 0 and tensor.shape[-1] != _NUM_NODES:
                raise ValueError(
                    f"Expected {name} of shape (*batch, {_NUM_NODES}) or a scalar, "
                    f"got {tuple(tensor.shape)}."
                )
        size = self.grid.size
        for name, tensor in on_grid.items():
            shape = tensor.shape
            if (
                tensor.dim() == 0
                or shape[-1] != size
                or (tensor.dim() > 1 and shape[-2] != _NUM_NODES)
            ):
                raise ValueError(
                    f"Expected {name} of shape (*batch, {_NUM_NODES}, {size}) or "
                    f"({size},), got {tuple(shape)}."
                )
        try:
            torch.broadcast_shapes(*self._batch_shapes().values())
        except RuntimeError as error:
            raise ValueError(f"Batch shapes do not broadcast: {error}") from error
        if not validate:
            return
        check_values(
            {**per_node, **on_grid},
            nonnegative=("demand", "volatility", "initial_density"),
            finite=("terminal_cost",),
        )
        density = self.initial_density.to(working_dtype(self.initial_density))
        # The midpoint rule of `meanflux.numerics.midpoint`, which `core`
        # does not import.
        mass = density.sum(dim=-1) * self.grid.spacing
        tol = math.sqrt(torch.finfo(self.initial_density.dtype).eps)
        if not bool(((mass - 1.0).abs() <= tol).all()):
            raise ValueError(
                f"Expected initial_density of mass 1 within {tol:.1e}, "
                "as the midpoint rule integrates it."
            )


@dataclass(frozen=True)
class FiniteHorizonResult:
    r"""Discrete equilibrium of a `FiniteHorizonProblem`.

    Index $n$ along the time dimension is the time point $t_n$ of the time
    grid, and index $i$ along the last dimension the grid point $x_i$.

    Attributes:
        value: Value function $u$, shape `(*batch, 1, Nt + 1, Nx)`.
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
