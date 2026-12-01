r"""Supply networks of a multi-echelon supply chain.

A supply network is a directed tree on the nodes $0, \dots, V - 1$. An edge
$(v, w)$ means that node $v$ supplies node $w$. Every node except the root
has exactly one supplier $s(w)$, a node $v$ has a set of customers $C(v)$,
and the leaves face external demand. The serial system of Clark and Scarf
(1960) is the tree in which every node has at most one customer.

The topology is given as Python integers and checked on the host when the
network is built, in $O(V)$ time and once. Tensors are rejected as input,
because reading their values would synchronise the device with the host.
On the device the network holds one index tensor, `edge_index`, which a
solver uses without reading it back. The topology is shared by every
scenario of a batch. Scenarios differ in the coefficients of the problem,
not in the network.

References:
    A. J. Clark and H. Scarf (1960). Optimal policies for a multi-echelon
    inventory problem. *Management Science*, 6(4), 475-490.
"""

from collections.abc import Iterable, Sequence
from typing import Self

import torch
from torch import nn

from meanflux.core._validation import validate_count, validate_index

__all__ = ["SupplyNetwork"]


class SupplyNetwork(nn.Module):
    r"""Directed tree of supply relations between the nodes of a supply chain.

    Node $w$ is supplied by node `supplier[w]`, and the root, which has no
    supplier, is marked by `None`. Nodes keep the labels given here, so
    index $v$ of every per-node tensor of shape `(*batch, V)` refers to the
    same node.

    The level of a node is its distance from the root, which has level 0.
    The edges are stored in `edge_index`, sorted by the level of the
    customer and then by its label. The edges into the nodes of one level
    therefore form one contiguous block of columns, whose bounds follow
    from `level_sizes` without reading the device.

    The network is a `torch.nn.Module` so that `edge_index` moves with
    `.to()` together with the problem that holds the network. It is a
    non-persistent buffer. The topology is defined by the constructor
    arguments, as the shape of `torch.nn.Linear` is defined by
    `in_features` and `out_features`, so `state_dict()` holds no entry for
    it, and loading a state dictionary cannot change the topology. The
    network defines no `forward`.

    Attributes:
        edge_index: Edges of the tree, shape `(2, num_nodes - 1)` and dtype
            `torch.int64`. Column $e$ holds the supplier `edge_index[0, e]`
            and the customer `edge_index[1, e]` of edge $e$. The same layout
            is used for `edge_index` in PyTorch Geometric and for the indices
            of `torch.sparse_coo_tensor`.

    Example:
        >>> from meanflux import SupplyNetwork
        >>> network = SupplyNetwork.serial(3)
        >>> network
        SupplyNetwork(num_nodes=3, root=0, num_levels=3)
        >>> network.supplier
        (None, 0, 1)
        >>> network.edge_index
        tensor([[0, 1],
                [1, 2]])
    """

    edge_index: torch.Tensor

    def __init__(
        self,
        supplier: Sequence[int | None],
        *,
        device: torch.device | str | None = None,
    ) -> None:
        """Build the network from the supplier of every node.

        Args:
            supplier: Supplier of each node, `supplier[w]` for node `w`, as
                Python integers in `[0, len(supplier))`. Exactly one entry,
                the root, is `None`.
            device: Device of `edge_index`. Defaults to the default device
                of PyTorch.

        Raises:
            TypeError: If an entry of `supplier` is neither `None` nor a
                Python integer.
            ValueError: If `supplier` is empty, an entry is out of range or
                names its own node, the number of roots is not one, or the
                supplier relation has a cycle.
        """
        super().__init__()
        suppliers = tuple(supplier)
        root, levels = _levels(suppliers)
        customers = [node for level in levels[1:] for node in level]
        edges = [[suppliers[node] for node in customers], customers]
        self._supplier = suppliers
        self._root = root
        self._level_sizes = tuple(len(level) for level in levels)
        self.register_buffer(
            "edge_index",
            torch.tensor(edges, dtype=torch.int64, device=device),
            persistent=False,
        )

    @classmethod
    def from_edges(
        cls,
        edges: Iterable[tuple[int, int]],
        *,
        device: torch.device | str | None = None,
    ) -> Self:
        r"""Build the network from its edges.

        A tree with $E$ edges has $V = E + 1$ nodes, so the nodes must be
        labelled $0, \dots, E$. The edges may come in any order.

        Args:
            edges: Pairs `(supplier, customer)` of Python integers.
            device: Device of `edge_index`. Defaults to the default device
                of PyTorch.

        Returns:
            The network with these edges.

        Raises:
            TypeError: If a node label is not a Python integer.
            ValueError: If a label is out of range, a node has two
                suppliers, or the edges do not form a tree.

        Example:
            >>> from meanflux import SupplyNetwork
            >>> SupplyNetwork.from_edges([(2, 0), (2, 1)]).supplier
            (2, 2, None)
        """
        pairs = list(edges)
        num_nodes = len(pairs) + 1
        supplier: list[int | None] = [None] * num_nodes
        for supplier_node, customer in pairs:
            validate_index(supplier_node, "supplier", size=num_nodes)
            validate_index(customer, "customer", size=num_nodes)
            if supplier[customer] is not None:
                raise ValueError(
                    f"Expected one supplier per node, got {supplier[customer]} "
                    f"and {supplier_node} for node {customer}."
                )
            supplier[customer] = supplier_node
        return cls(supplier, device=device)

    @classmethod
    def serial(
        cls, num_nodes: int, *, device: torch.device | str | None = None
    ) -> Self:
        """Build a serial network, in which node $v$ supplies node $v + 1$.

        Node 0 is the root and node `num_nodes - 1` is the only leaf.

        Args:
            num_nodes: Number of nodes, at least 1.
            device: Device of `edge_index`. Defaults to the default device
                of PyTorch.

        Returns:
            The serial network.

        Raises:
            TypeError: If `num_nodes` is not a Python integer.
            ValueError: If `num_nodes < 1`.
        """
        validate_count(num_nodes, "num_nodes", minimum=1)
        return cls([None, *range(num_nodes - 1)], device=device)

    @classmethod
    def distribution(
        cls, branching: Sequence[int], *, device: torch.device | str | None = None
    ) -> Self:
        """Build a distribution network in which each level branches evenly.

        Every node at level $k$ supplies `branching[k]` customers, so the
        network has `len(branching) + 1` levels. Nodes are labelled level by
        level, and the customers of a node get consecutive labels. An empty
        `branching` gives a single node.

        Args:
            branching: Number of customers of each node of a level, as
                Python integers of at least 1, from the root downwards.
            device: Device of `edge_index`. Defaults to the default device
                of PyTorch.

        Returns:
            The distribution network.

        Raises:
            TypeError: If an entry of `branching` is not a Python integer.
            ValueError: If an entry of `branching` is less than 1.

        Example:
            >>> from meanflux import SupplyNetwork
            >>> network = SupplyNetwork.distribution([2, 2])
            >>> network.level_sizes
            (1, 2, 4)
            >>> network.supplier
            (None, 0, 0, 1, 1, 2, 2)
        """
        supplier: list[int | None] = [None]
        level_start, level_size = 0, 1
        for level, customers in enumerate(branching):
            validate_count(customers, f"branching[{level}]", minimum=1)
            supplier.extend(
                node
                for node in range(level_start, level_start + level_size)
                for _ in range(customers)
            )
            level_start, level_size = level_start + level_size, level_size * customers
        return cls(supplier, device=device)

    @property
    def supplier(self) -> tuple[int | None, ...]:
        """Supplier of each node, `None` for the root."""
        return self._supplier

    @property
    def num_nodes(self) -> int:
        """Number of nodes $V$."""
        return len(self._supplier)

    @property
    def root(self) -> int:
        """Label of the root, the only node without a supplier."""
        return self._root

    @property
    def level_sizes(self) -> tuple[int, ...]:
        r"""Number of nodes at each level, from the root (level 0) downwards.

        The edges into the nodes of level $k \ge 1$ are
        `edge_index[:, sum(level_sizes[1:k]) : sum(level_sizes[1 : k + 1])]`.
        """
        return self._level_sizes

    def extra_repr(self) -> str:
        """Return the size of the network for the module representation."""
        return (
            f"num_nodes={self.num_nodes}, root={self.root}, "
            f"num_levels={len(self._level_sizes)}"
        )


def _levels(supplier: tuple[int | None, ...]) -> tuple[int, list[list[int]]]:
    """Check that `supplier` describes a tree and return its root and levels.

    Args:
        supplier: Supplier of each node, `None` for the root.

    Returns:
        The root and the nodes of each level, each level sorted by label.

    Raises:
        TypeError: If an entry is neither `None` nor a Python integer.
        ValueError: If the entries do not describe a tree.
    """
    num_nodes = len(supplier)
    if num_nodes == 0:
        raise ValueError("Expected at least one node, got an empty supplier list.")
    customers: list[list[int]] = [[] for _ in range(num_nodes)]
    roots: list[int] = []
    for node, supplier_node in enumerate(supplier):
        if supplier_node is None:
            roots.append(node)
            continue
        validate_index(supplier_node, f"supplier[{node}]", size=num_nodes)
        if supplier_node == node:
            raise ValueError(f"Expected node {node} not to supply itself.")
        customers[supplier_node].append(node)
    if len(roots) != 1:
        raise ValueError(
            f"Expected exactly one root (supplier None), got {len(roots)}: {roots}."
        )
    levels = [roots]
    while next_level := sorted(
        customer for node in levels[-1] for customer in customers[node]
    ):
        levels.append(next_level)
    reached = sum(len(level) for level in levels)
    if reached != num_nodes:
        visited = {node for level in levels for node in level}
        unreached = [node for node in range(num_nodes) if node not in visited]
        raise ValueError(
            f"Expected a tree, but nodes {unreached} cannot be reached from the "
            f"root {roots[0]}, so their suppliers form a cycle."
        )
    return roots[0], levels
