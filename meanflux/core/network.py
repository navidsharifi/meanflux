r"""Supply networks of a multi-echelon supply chain.

A supply network is a directed tree on the nodes $0, \dots, V - 1$. An edge
$(v, w)$ means that node $v$ supplies node $w$. Every node except the root
has exactly one supplier $s(w)$, a node $v$ has a set of customers $C(v)$,
and the leaves face external demand. The serial system of Clark and Scarf
(1960) is the tree in which every node has at most one customer.

The topology is given as Python integers and checked on the host when the
network is built, in $O(V)$ time and once. Tensors are rejected as input,
because reading their values would synchronise the device with the host.
On the device the network holds index tensors only, `edge_index` and the
table behind `SupplyNetwork.sum_customers` and `SupplyNetwork.gather_supplier`,
which a solver uses without reading them back. The topology is shared by every
scenario of a batch. Scenarios differ in the coefficients of the problem,
not in the network.

References:
    A. J. Clark and H. Scarf (1960). Optimal policies for a multi-echelon
    inventory problem. *Management Science*, 6(4), 475-490.
"""

from collections.abc import Iterable, Sequence
from typing import Self

import torch
import torch.nn.functional as F
from torch import nn

from meanflux.core._validation import validate_count, validate_index
from meanflux.core.precision import working_dtype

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
    network defines no `forward`. Its two computations are adjoint to each
    other. `sum_customers` adds a quantity of the customers of every node,
    and `gather_supplier` reads a quantity of the supplier of every node.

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
    _customer_index: torch.Tensor
    _customer_row: torch.Tensor
    _row_supplier: torch.Tensor
    _supplier_slot: torch.Tensor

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
        num_nodes = len(suppliers)
        root, levels, customers = _levels(suppliers)
        ordered = [node for level in levels[1:] for node in level]
        edges = [[suppliers[node] for node in ordered], ordered]
        # One row per node that has customers, padded to the largest number
        # of customers with the index `num_nodes`, which `sum_customers`
        # points at a zero. A node without customers gets the row after the
        # last one, which is a zero as well.
        suppliers_with_customers = [
            node for node in range(num_nodes) if customers[node]
        ]
        width = max(
            (len(customers[node]) for node in suppliers_with_customers), default=1
        )
        table = [
            customers[node] + [num_nodes] * (width - len(customers[node]))
            for node in suppliers_with_customers
        ]
        rows = [len(table)] * num_nodes
        for row, node in enumerate(suppliers_with_customers):
            rows[node] = row
        # The position of every node in the flattened table, and the slot
        # after the table, which `gather_supplier` points at a zero, for the
        # root.
        slots = [len(table) * width] * num_nodes
        for row, node in enumerate(suppliers_with_customers):
            for column, customer in enumerate(customers[node]):
                slots[customer] = row * width + column
        self._supplier = suppliers
        self._root = root
        self._level_sizes = tuple(len(level) for level in levels)
        self.register_buffer(
            "edge_index",
            torch.tensor(edges, dtype=torch.int64, device=device),
            persistent=False,
        )
        self.register_buffer(
            "_customer_index",
            torch.tensor(table, dtype=torch.int64, device=device).reshape(-1, width),
            persistent=False,
        )
        self.register_buffer(
            "_customer_row",
            torch.tensor(rows, dtype=torch.int64, device=device),
            persistent=False,
        )
        self.register_buffer(
            "_row_supplier",
            torch.tensor(suppliers_with_customers, dtype=torch.int64, device=device),
            persistent=False,
        )
        self.register_buffer(
            "_supplier_slot",
            torch.tensor(slots, dtype=torch.int64, device=device),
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

    def sum_customers(self, values: torch.Tensor) -> torch.Tensor:
        r"""Sum a per-node quantity over the customers of every node.

        Entry $v$ of the result is $\sum_{w \in C(v)} \text{values}_w$, and
        zero for a node without customers. This is how a quantity of the
        customers, such as their orders, reaches their supplier.

        The sum is deterministic. It gathers the customers of each node
        into a padded table and adds them in the order of their labels, so
        two runs give the same bits on every device. A scatter-add over
        `edge_index` (`torch.Tensor.index_add`) computes the same sum, but
        PyTorch documents it as possibly nondeterministic on a CUDA device.
        The table holds one entry per node with customers and per customer
        slot, so the sum needs `(*batch, I * D)` numbers of working memory,
        where $I$ is the number of nodes that have customers and $D$ the
        largest number of customers of a node. For the serial and the
        distribution networks this equals the number of edges.

        The routine never synchronises the device with the host. It is
        differentiable to any order, and half-precision values are summed
        in float32, see `meanflux.core.working_dtype`.

        Args:
            values: Per-node values of shape `(*batch, num_nodes)`, on the
                device of the network.

        Returns:
            The sums, with the shape and the dtype of `values`.

        Raises:
            TypeError: If `values` is not a floating-point tensor.
            ValueError: If the last dimension of `values` is not
                `num_nodes`.

        Example:
            >>> import torch
            >>> from meanflux import SupplyNetwork
            >>> network = SupplyNetwork.distribution([2])
            >>> network.sum_customers(torch.tensor([1.0, 2.0, 4.0]))
            tensor([6., 0., 0.])
        """
        self._check_values(values)
        padded = F.pad(values.to(working_dtype(values)), (0, 1))
        sums = (
            padded.index_select(-1, self._customer_index.view(-1))
            .unflatten(-1, self._customer_index.shape)
            .sum(-1)
        )
        return F.pad(sums, (0, 1)).index_select(-1, self._customer_row).to(values.dtype)

    def gather_supplier(self, values: torch.Tensor) -> torch.Tensor:
        r"""Read a per-node quantity of the supplier of every node.

        Entry $w$ of the result is $\text{values}_{s(w)}$, and zero for the
        root, which has no supplier. This is how a quantity of a supplier,
        such as its stockout probability, reaches its customers. It is the
        adjoint of `sum_customers`, so for all per-node $a$ and $b$,
        $\langle \text{sum\_customers}(a), b \rangle = \langle a,
        \text{gather\_supplier}(b) \rangle$.

        The value of a supplier goes to all its customers, so the gradient
        of a plain gather adds the customers of each supplier with a
        scatter-add, which PyTorch documents as possibly nondeterministic
        on a CUDA device. The routine instead reads the supplier of each
        row of the table of `sum_customers` once, repeats it over the
        customer slots of the row and picks the slot of every node. Both
        reads have distinct indices, and the gradient of the repetition is
        a sum over the slots of a row, so the result and its gradient give
        the same bits on every run. It needs `(*batch, I * D)` numbers of
        working memory, as `sum_customers` does.

        The routine never synchronises the device with the host. It is
        differentiable to any order, and half-precision values are read in
        float32, see `meanflux.core.working_dtype`.

        Args:
            values: Per-node values of shape `(*batch, num_nodes)`, on the
                device of the network.

        Returns:
            The values of the suppliers, with the shape and the dtype of
            `values`.

        Raises:
            TypeError: If `values` is not a floating-point tensor.
            ValueError: If the last dimension of `values` is not
                `num_nodes`.

        Example:
            >>> import torch
            >>> from meanflux import SupplyNetwork
            >>> network = SupplyNetwork.distribution([2])
            >>> network.gather_supplier(torch.tensor([1.0, 2.0, 4.0]))
            tensor([0., 1., 1.])
        """
        self._check_values(values)
        width = self._customer_index.shape[-1]
        rows = values.to(working_dtype(values)).index_select(-1, self._row_supplier)
        slots = rows.unsqueeze(-1).expand(*rows.shape, width).flatten(-2)
        gathered = F.pad(slots, (0, 1)).index_select(-1, self._supplier_slot)
        return gathered.to(values.dtype)

    def _check_values(self, values: torch.Tensor) -> None:
        """Check the dtype and the node dimension of per-node values."""
        if not values.dtype.is_floating_point:
            raise TypeError(f"Expected a floating-point tensor, got {values.dtype}.")
        if values.dim() == 0 or values.shape[-1] != self.num_nodes:
            raise ValueError(
                f"Expected values of shape (*batch, {self.num_nodes}), "
                f"got {tuple(values.shape)}."
            )

    def extra_repr(self) -> str:
        """Return the size of the network for the module representation."""
        return (
            f"num_nodes={self.num_nodes}, root={self.root}, "
            f"num_levels={len(self._level_sizes)}"
        )


def _levels(
    supplier: tuple[int | None, ...],
) -> tuple[int, list[list[int]], list[list[int]]]:
    """Check that `supplier` describes a tree and return its structure.

    Args:
        supplier: Supplier of each node, `None` for the root.

    Returns:
        The root, the nodes of each level, and the customers of each node,
        each list sorted by label.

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
    return roots[0], levels, customers
