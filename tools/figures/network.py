"""Data of the supply-network figure.

The figure draws three supply networks, moves goods from every supplier to
its customers and orders back, and sizes every node by the total demand of
the leaves it serves. The structure comes from `SupplyNetwork`, and the
totals from repeated calls of `SupplyNetwork.sum_customers`.
"""

from typing import Any

import torch

from meanflux import SupplyNetwork

__all__ = ["describe", "figure", "structure"]

# A tree with uneven branching, given as (supplier, customer) edges.
_MIXED_EDGES = [
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 4),
    (1, 5),
    (2, 6),
    (3, 7),
    (3, 8),
    (3, 9),
    (6, 10),
    (6, 11),
]


def structure(network: SupplyNetwork) -> dict[str, Any]:
    """Return the structure of a network as the figures draw it.

    Args:
        network: The network to describe.

    Returns:
        A mapping with the supplier and the level of every node,
        `edge_index` as nested lists and `level_sizes`.
    """
    edges = network.edge_index.tolist()
    order = [network.root, *edges[1]]
    levels = [0] * network.num_nodes
    start = 0
    for level, size in enumerate(network.level_sizes):
        for node in order[start : start + size]:
            levels[node] = level
        start += size
    return {
        "supplier": list(network.supplier),
        "level": levels,
        "edge_index": edges,
        "level_sizes": list(network.level_sizes),
    }


def describe(network: SupplyNetwork, *, name: str, seed: int) -> dict[str, Any]:
    r"""Return the structure of a network and the demand it serves.

    Each leaf gets a demand rate drawn uniformly from $[1, 3]$, and every
    other node the total demand of the leaves below it. The total satisfies
    $D_v = d_v + \sum_{w \in C(v)} D_w$, which one call of `sum_customers`
    per level solves from the leaves upwards.

    Args:
        network: The network to describe.
        name: Name shown in the selector of the figure.
        seed: Seed of the demand rates.

    Returns:
        A mapping with the name, the entries of `structure`, the leaf
        demand and the total demand of every node.
    """
    leaves = [node not in set(network.supplier) for node in range(network.num_nodes)]
    generator = torch.Generator().manual_seed(seed)
    rates = 1.0 + 2.0 * torch.rand(network.num_nodes, generator=generator)
    demand = torch.where(torch.tensor(leaves), rates, torch.zeros_like(rates))
    total = demand
    for _ in range(len(network.level_sizes) - 1):
        total = demand + network.sum_customers(total)
    return {
        "name": name,
        **structure(network),
        "demand": [round(value, 2) for value in demand.tolist()],
        "total": [round(value, 2) for value in total.tolist()],
    }


def figure() -> dict[str, Any]:
    """Return the data of the supply-network figure.

    Returns:
        A mapping with one entry per network: an evenly branching
        distribution network, a tree with uneven branching, and a serial
        chain.
    """
    return {
        "networks": [
            describe(SupplyNetwork.distribution([2, 3]), name="Distribution", seed=1),
            describe(SupplyNetwork.from_edges(_MIXED_EDGES), name="Mixed tree", seed=2),
            describe(SupplyNetwork.serial(4), name="Serial", seed=0),
        ]
    }
