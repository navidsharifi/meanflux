r"""Order flow from the customers of a node to their supplier.

Demand moves upstream in a supply network. A leaf faces an exogenous demand
rate, and every other node $v$ faces the orders of its customers $C(v)$,

$$
D_v = \sum_{w \in C(v)} \kappa_w \int q_w(x) \, m_w(x) \, dx ,
$$

where $q_w$ is the order rate of a firm at node $w$ in inventory state $x$,
$m_w$ the density of those firms and $\kappa_w > 0$ the mass of firms at
node $w$ per unit mass of firms at its supplier, so that $D_v$ is the
demand rate of one firm at node $v$. The demand of a node depends on the
joint law of the states and the controls of its customers, which makes the
network game a mean field game of controls (Cardaliaguet and Lehalle,
2018).

The integral is the midpoint rule of `meanflux.numerics.midpoint`,
$h \sum_i q_{w,i} \, m_{w,i}$, the expectation of the order rate under the
density that is constant on each cell, and the sum over the customers is
`meanflux.SupplyNetwork.sum_customers`, deterministic on every device. With
the order rate at the central difference of the value function, as in
`meanflux.FiniteHorizonResult.order_rate`, this is the discrete aggregate
of the finite-difference scheme of Achdou and Kobeissi (2021), whose time
step pairs the control of the value $u^n$ with the density $m^{n+1}$ of the
implicit Fokker-Planck step.

References:
    P. Cardaliaguet and C.-A. Lehalle (2018). Mean field game of controls
    and an application to trade crowding. *Mathematics and Financial
    Economics*, 12(3), 335-363.

    Y. Achdou and Z. Kobeissi (2021). Mean field games of controls: finite
    difference approximations. *Mathematics in Engineering*, 3(3), 1-35.
"""

import torch

from meanflux.core._validation import positive_float, validate_tensors
from meanflux.core.grid import Grid
from meanflux.core.network import SupplyNetwork
from meanflux.core.precision import working_dtype

__all__ = ["order_flow"]


def order_flow(
    order_rate: torch.Tensor,
    density: torch.Tensor,
    *,
    network: SupplyNetwork,
    grid: Grid,
    population_weight: torch.Tensor | float = 1.0,
) -> torch.Tensor:
    r"""Return the demand that the orders of its customers place on every node.

    Entry $v$ of the result is
    $D_v = \sum_{w \in C(v)} \kappa_w \, h \sum_i q_{w,i} \, m_{w,i}$, and
    zero for a leaf, whose demand is exogenous. The node dimension sits
    right before the grid, as for the Hamiltonians. A trajectory of shape
    `(*batch, V, Nt + 1, Nx)` is passed as `trajectory.movedim(-2, -3)`, so
    that time becomes a batch dimension and the result has the shape
    `(*batch, Nt + 1, V)`.

    The routine is differentiable to any order, never synchronises the
    device with the host, and computes in the
    `meanflux.core.working_dtype` of its inputs. It forms the products
    $q_{w,i} m_{w,i}$ inside one batched matrix product, so it allocates no
    temporary of the size of its inputs.

    Args:
        order_rate: Order rates $q_{v,i}$ at the grid points, shape
            `(*batch, V, Nx)`, for example `FiniteHorizonResult.order_rate`
            at one time point.
        density: Densities $m_{v,i}$, shape `(*batch, V, Nx)`, broadcastable
            against `order_rate`, with its dtype and device.
        network: Supply network of the `V` nodes, on the device of the
            inputs.
        grid: Grid of the inventory, with `Nx` points.
        population_weight: Mass $\kappa_w > 0$ of the firms at each node per
            unit mass of firms at its supplier, a positive Python number or
            a tensor of shape `(*batch, V)` with the dtype and device of the
            inputs. The entry of the root is not used.

    Returns:
        The demand $D_v$ of every node, with the broadcast batch shape of
        the inputs and `V` as the last dimension, and the dtype and device
        of the inputs.

    Raises:
        TypeError: If `network` is not a `SupplyNetwork`, `grid` is not a
            `Grid`, the inputs are not real floating-point tensors of one
            dtype, or `population_weight` is neither a Python real number
            nor a tensor.
        ValueError: If the inputs are on different devices, their shapes do
            not broadcast, they have fewer than two dimensions, their last
            two dimensions are not `(V, Nx)`, or a Python
            `population_weight` is not finite and positive.

    Example:
        A retailer (node 1) that orders at the rate 2 everywhere supplies
        its demand to the factory (node 0), which itself orders at the
        rate 1. Twice as many retailers as factories double the demand of a
        factory.

        >>> import torch
        >>> from meanflux import Grid, SupplyNetwork
        >>> from meanflux.coupling import order_flow
        >>> grid = Grid(lower=0.0, upper=1.0, size=5)
        >>> order_rate = torch.tensor([[1.0], [2.0]]).expand(2, 5)
        >>> density = torch.full((2, 5), 0.8)
        >>> order_flow(
        ...     order_rate,
        ...     density,
        ...     network=SupplyNetwork.serial(2),
        ...     grid=grid,
        ...     population_weight=2.0,
        ... )
        tensor([4., 0.])
    """
    weight = _validate(order_rate, density, network, grid, population_weight)
    work = working_dtype(order_rate)
    if isinstance(weight, torch.Tensor):
        weight = weight.to(work)
    orders = torch.matmul(
        order_rate.to(work).unsqueeze(-2), density.to(work).unsqueeze(-1)
    )[..., 0, 0]
    flow = network.sum_customers(torch.mul(orders, weight).mul_(grid.spacing))
    return flow.to(order_rate.dtype)


def _validate(
    order_rate: torch.Tensor,
    density: torch.Tensor,
    network: SupplyNetwork,
    grid: Grid,
    population_weight: torch.Tensor | float,
) -> torch.Tensor | float:
    """Check the arguments of `order_flow` from metadata, return the weight."""
    if not isinstance(network, SupplyNetwork):
        raise TypeError(
            f"Expected network to be a SupplyNetwork, got {type(network).__name__}."
        )
    if not isinstance(grid, Grid):
        raise TypeError(f"Expected grid to be a Grid, got {type(grid).__name__}.")
    tensors = [order_rate, density]
    weight: torch.Tensor | float
    if isinstance(population_weight, torch.Tensor):
        weight = population_weight
        tensors.append(weight)
    else:
        weight = positive_float(population_weight, "population_weight")
    validate_tensors(*tensors)
    if order_rate.device != network.edge_index.device:
        raise ValueError(
            f"Expected the network on {order_rate.device}, "
            f"got {network.edge_index.device}."
        )
    try:
        shape = torch.broadcast_shapes(order_rate.shape, density.shape)
        if isinstance(weight, torch.Tensor):
            torch.broadcast_shapes(shape[:-1], weight.shape)
    except RuntimeError as error:
        raise ValueError(f"Input shapes do not broadcast: {error}") from error
    expected = (network.num_nodes, grid.size)
    if len(shape) < 2 or tuple(shape[-2:]) != expected:
        raise ValueError(
            f"Expected order_rate and density of shape (*batch, {expected[0]}, "
            f"{expected[1]}), got {tuple(order_rate.shape)} and "
            f"{tuple(density.shape)}."
        )
    return weight
