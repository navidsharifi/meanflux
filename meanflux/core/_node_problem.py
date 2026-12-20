"""Data that every mean field game of the nodes of a supply chain holds.

`_NodeProblem` is the private base of `meanflux.core.FiniteHorizonProblem`
and `meanflux.core.ErgodicProblem`, in the way `torch.nn.modules.loss._Loss`
serves the losses of PyTorch. It registers the Hamiltonian, the coupling
cost, the grid, the demand and the volatility, checks the dtype, the
device, the node dimension and the batch shape of every tensor, and
flattens the batch for solves in chunks. A subclass sets its number of
nodes through `num_nodes`, adds its own functions on the grid through
`_on_grid`, its paths in time through `_paths` and its own value checks
through `_check_values`. `_node_tensors` selects nodes, as
`_scenario_tensors` selects scenarios, for solves of part of a network.

Three kinds of tensors carry the node dimension $V$. A coefficient per node
has shape `(*batch, V)`, a path in time `(*batch, V, T)` with `T` one of
`_path_lengths`, and a function on the grid `(*batch, V, Nx)` or `(Nx,)`.
Each may also be a scalar, which broadcasts over every node.
"""

import itertools
from collections.abc import Mapping

import torch
from torch import nn

from meanflux.core._coefficients import (
    check_dtype_and_device,
    check_values,
    register_coefficient,
)
from meanflux.core.coupling_cost_base import CouplingCost
from meanflux.core.grid import Grid
from meanflux.core.hamiltonian_base import Hamiltonian
from meanflux.core.network import SupplyNetwork

_NUM_NODES = 1


class _NodeProblem(nn.Module):
    """Hamiltonian, coupling cost, grid, demand and volatility of the nodes.

    The base holds one node. A subclass registers its own tensors after
    `__init__` and then calls `_check`.
    """

    demand: torch.Tensor
    volatility: torch.Tensor
    coupling_cost: CouplingCost | None

    def __init__(
        self,
        *,
        hamiltonian: Hamiltonian,
        grid: Grid,
        demand: torch.Tensor | float,
        volatility: torch.Tensor | float,
        coupling_cost: CouplingCost | None,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        """Register the data of the node, Python numbers in `dtype` on `device`.

        Raises:
            TypeError: If the Hamiltonian, the grid or the coupling cost has
                the wrong type, or the demand or the volatility is neither a
                tensor nor a real number.
            ValueError: If a Python number is not finite.
        """
        super().__init__()
        for name, value, kind in (
            ("hamiltonian", hamiltonian, Hamiltonian),
            ("grid", grid, Grid),
        ):
            if not isinstance(value, kind):
                raise TypeError(
                    f"Expected {name} to be a {kind.__name__}, "
                    f"got {type(value).__name__}."
                )
        if coupling_cost is not None and not isinstance(coupling_cost, CouplingCost):
            raise TypeError(
                "Expected coupling_cost to be a CouplingCost or None, "
                f"got {type(coupling_cost).__name__}."
            )
        self.hamiltonian = hamiltonian
        self.coupling_cost = coupling_cost
        self.grid = grid
        for name, coefficient in (("demand", demand), ("volatility", volatility)):
            register_coefficient(self, name, coefficient, device=device, dtype=dtype)

    @property
    def num_nodes(self) -> int:
        """Number of nodes `V`, one unless a subclass says otherwise."""
        return _NUM_NODES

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
            **{name: tensor.shape[:-2] for name, tensor in self._paths().items()},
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
        tensors = self._per_node() | self._paths() | self._on_grid()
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

    def _node_tensors(self, index: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return every tensor with a node dimension at the nodes of `index`.

        The node dimension is the last of a coefficient per node and the
        second to last of a path or a function on the grid. Scalars and
        functions on the grid without a node dimension broadcast over any
        selection and are left out. The keys are those of `named_parameters`
        and `named_buffers`, the form that `torch.func.functional_call`
        takes. Each selection is a copy of the selected nodes only.

        Args:
            index: Labels of the selected nodes, an int64 tensor of shape
                `(n,)` on the device of the problem.

        Returns:
            The selected tensors, with `n` in place of `V`.
        """
        selected = {
            name: tensor.index_select(-1, index)
            for name, tensor in self._per_node().items()
            if tensor.dim() > 0
        }
        for name, tensor in (self._paths() | self._on_grid()).items():
            if tensor.dim() > 1:
                selected[name] = tensor.index_select(-2, index)
        return selected

    def extra_repr(self) -> str:
        """Show the grid, which is a plain attribute."""
        return f"grid={self.grid!r}"

    def _per_node(self) -> dict[str, torch.Tensor]:
        """Return the coefficients per node, those of the submodules included.

        The network holds integer indices, not coefficients, and is left out.
        """
        tensors = {"demand": self.demand, "volatility": self.volatility}
        for prefix, module in self.named_children():
            if isinstance(module, SupplyNetwork):
                continue
            for name, tensor in itertools.chain(
                module.named_parameters(), module.named_buffers()
            ):
                tensors[f"{prefix}.{name}"] = tensor
        return tensors

    def _paths(self) -> dict[str, torch.Tensor]:
        """Return the paths in time, none in the base."""
        return {}

    def _path_lengths(self) -> tuple[int, ...]:
        """Return the sizes that the time dimension of a path may have."""
        return (1,)

    def _on_grid(self) -> dict[str, torch.Tensor]:
        """Return the functions on the grid, none in the base."""
        return {}

    def _check(self, validate: bool) -> None:
        """Check dtypes, devices and shapes, and the values if `validate`.

        Raises:
            TypeError: If the tensors are not real floating-point tensors of
                one dtype.
            ValueError: If the tensors are on different devices, a shape does
                not match the node dimension or the grid, the batch shapes do
                not broadcast, or, with `validate`, a value is out of range.
        """
        per_node, paths, on_grid = self._per_node(), self._paths(), self._on_grid()
        check_dtype_and_device(per_node | paths | on_grid)
        nodes = self.num_nodes
        for name, tensor in per_node.items():
            if tensor.dim() > 0 and tensor.shape[-1] != nodes:
                raise ValueError(
                    f"Expected {name} of shape (*batch, {nodes}) or a scalar, "
                    f"got {tuple(tensor.shape)}."
                )
        lengths = self._path_lengths()
        for name, tensor in paths.items():
            if tensor.dim() > 0 and (
                tensor.dim() < 2
                or tensor.shape[-2] != nodes
                or tensor.shape[-1] not in lengths
            ):
                expected = " or ".join(f"(*batch, {nodes}, {n})" for n in lengths)
                raise ValueError(
                    f"Expected {name} of shape {expected} or a scalar, "
                    f"got {tuple(tensor.shape)}."
                )
        size = self.grid.size
        for name, tensor in on_grid.items():
            shape = tensor.shape
            if (
                tensor.dim() == 0
                or shape[-1] != size
                or (tensor.dim() > 1 and shape[-2] != nodes)
            ):
                raise ValueError(
                    f"Expected {name} of shape (*batch, {nodes}, {size}) or "
                    f"({size},), got {tuple(shape)}."
                )
        try:
            torch.broadcast_shapes(*self._batch_shapes().values())
        except RuntimeError as error:
            raise ValueError(f"Batch shapes do not broadcast: {error}") from error
        if validate:
            self._check_values(per_node | paths | on_grid)

    def _check_values(self, tensors: Mapping[str, torch.Tensor]) -> None:
        """Check the values of the tensors, which reads them on the host.

        Raises:
            ValueError: If the demand is negative or the volatility out of
                its range, or a value is not finite.
        """
        check_values(tensors, nonnegative=("demand", "volatility"))
