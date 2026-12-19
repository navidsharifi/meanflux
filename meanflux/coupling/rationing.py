r"""Rationing of the orders of a node by the stockouts of its supplier.

Shortages move downstream in a supply network. A firm at node $w$ is
matched at random with a firm at its supplier $s(w)$ and receives its
order only if that firm holds stock. The fraction of orders that are
filled is then the fill factor

$$
\varphi_w = 1 - \pi_{s(w)} , \qquad
\pi_v = \int_{-\infty}^{0} m_v(x) \, dx ,
$$

where $\pi_v$ is the stockout probability of a firm at node $v$, and
$\varphi = 1$ at the root, whose supply is not rationed. The fill factor
scales the order rate in the dynamics $dX = (\varphi q - D) \, dt +
\sigma \, dW$ of `meanflux.core.Hamiltonian`. Without rationing,
$\varphi \equiv 1$, the network game is triangular and can be solved from
the leaves to the root.

The stockout probability is the lower partial moment of order 0 at zero of
`meanflux.numerics.lower_partial_moment`, exact for the density that is
constant on each cell, so it is continuous and piecewise linear in the
density whether or not zero is a grid point. The value of the supplier
reaches its customers through `meanflux.SupplyNetwork.gather_supplier`,
whose result and gradient are deterministic on every device.
"""

import torch

from meanflux.core.grid import Grid
from meanflux.core.network import SupplyNetwork
from meanflux.core.precision import working_dtype
from meanflux.coupling._network_inputs import check_network_inputs
from meanflux.numerics.quadrature import lower_partial_moment

__all__ = ["fill_factor"]


def fill_factor(
    density: torch.Tensor, *, network: SupplyNetwork, grid: Grid
) -> torch.Tensor:
    r"""Return the fraction of the orders of every node that its supplier fills.

    Entry $w$ of the result is $\varphi_w = 1 - \pi_{s(w)}$, with the
    stockout probability $\pi_v$ of the density of node $v$ below zero, and
    1 at the root. The node dimension sits right before the grid, as for
    `meanflux.coupling.order_flow`, and a trajectory is passed with time
    moved before the nodes. For densities that are nonnegative and of mass
    at most one, the fill factor lies in $[0, 1]$.

    The routine is differentiable to any order, never synchronises the
    device with the host, and computes in the
    `meanflux.core.working_dtype` of the density. Its largest temporary has
    the shape of the density.

    Args:
        density: Densities $m_{v,i}$ of the nodes at the grid points, shape
            `(*batch, V, Nx)`.
        network: Supply network of the `V` nodes, on the device of the
            density.
        grid: Grid of the inventory, with `Nx` points.

    Returns:
        The fill factor of every node, shape `(*batch, V)`, with the dtype
        and device of the density.

    Raises:
        TypeError: If `network` is not a `SupplyNetwork`, `grid` is not a
            `Grid`, or `density` is not a real floating-point tensor.
        ValueError: If `density` is on another device than the network, or
            its last two dimensions are not `(V, Nx)`.

    Example:
        A factory (node 0) with a quarter of its firms out of stock fills
        three quarters of the orders of the retailer (node 1), and the
        factory itself is not rationed.

        >>> import torch
        >>> from meanflux import Grid, SupplyNetwork
        >>> from meanflux.coupling import fill_factor
        >>> grid = Grid(lower=-0.5, upper=2.5, size=4)
        >>> density = torch.tensor([[0.25, 0.25, 0.25, 0.25], [0.0, 0.0, 1.0, 0.0]])
        >>> fill_factor(density, network=SupplyNetwork.serial(2), grid=grid)
        tensor([1.0000, 0.7500])
    """
    check_network_inputs(network, grid, density)
    work = density.to(working_dtype(density))
    stockout = lower_partial_moment(work, 0.0, grid=grid)
    return torch.rsub(network.gather_supplier(stockout), 1.0).to(density.dtype)
