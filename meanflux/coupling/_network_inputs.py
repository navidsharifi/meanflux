"""Argument checks shared by the couplings between the nodes of a network."""

import torch

from meanflux.core._validation import validate_tensors
from meanflux.core.grid import Grid
from meanflux.core.network import SupplyNetwork


def check_network_inputs(
    network: SupplyNetwork, grid: Grid, *grid_functions: torch.Tensor
) -> torch.Size:
    """Check per-node grid functions from metadata, return their broadcast shape.

    Args:
        network: Supply network of the nodes.
        grid: Grid of the inventory.
        *grid_functions: Tensors of shape `(*batch, V, Nx)`, broadcastable
            against each other.

    Returns:
        The broadcast shape of `grid_functions`.

    Raises:
        TypeError: If `network` is not a `SupplyNetwork`, `grid` is not a
            `Grid`, or the tensors are not real floating-point tensors of
            one dtype.
        ValueError: If the tensors are on different devices or on another
            device than the network, their shapes do not broadcast, or the
            last two dimensions of the broadcast shape are not `(V, Nx)`.
    """
    if not isinstance(network, SupplyNetwork):
        raise TypeError(
            f"Expected network to be a SupplyNetwork, got {type(network).__name__}."
        )
    if not isinstance(grid, Grid):
        raise TypeError(f"Expected grid to be a Grid, got {type(grid).__name__}.")
    validate_tensors(*grid_functions)
    device = grid_functions[0].device
    if device != network.edge_index.device:
        raise ValueError(
            f"Expected the network on {device}, got {network.edge_index.device}."
        )
    try:
        shape = torch.broadcast_shapes(*(tensor.shape for tensor in grid_functions))
    except RuntimeError as error:
        raise ValueError(f"Input shapes do not broadcast: {error}") from error
    expected = (network.num_nodes, grid.size)
    if len(shape) < 2 or tuple(shape[-2:]) != expected:
        found = " and ".join(str(tuple(tensor.shape)) for tensor in grid_functions)
        raise ValueError(
            f"Expected grid functions of shape (*batch, {expected[0]}, "
            f"{expected[1]}), got {found}."
        )
    return torch.Size(shape)
