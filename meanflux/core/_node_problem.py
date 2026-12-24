"""Data that every mean field game of the nodes of a supply chain holds.

`_NodeProblem` is the private base of `meanflux.core.FiniteHorizonProblem`
and `meanflux.core.ErgodicProblem`, in the way `torch.nn.modules.loss._Loss`
serves the losses of PyTorch. It registers the Hamiltonian, the coupling
cost, the grid, the demand, the volatility, the fill factor, the network
and the population weight, checks the dtype, the device, the node
dimension and the batch shape of every tensor, and flattens the batch for
solves in chunks. A subclass states its number of nodes without a network
through `_num_independent_nodes`, adds its own functions on the grid
through `_on_grid`, names its paths in time through `_paths` and its
trajectories through `_trajectories`, and adds its own value checks through
`_check_values`. `_node_tensors` selects nodes, as `_scenario_tensors`
selects scenarios, for solves of part of a network, and `_tensors_along`
puts one batch dimension first, for solves of a sequence of problems.

Four kinds of tensors carry the node dimension $V$. A coefficient per node
has shape `(*batch, V)`, a path in time `(*batch, V, T)` with `T` one of
`_path_lengths`, a function on the grid `(*batch, V, Nx)` or `(Nx,)`, and a
trajectory `(*batch, V, T, Nx)` with `T` the number of time points. A
coefficient and a path may also be a scalar, which broadcasts over every
node.

Every problem takes an optional `density_guess`, a guess of the density of
its equilibrium, which a subclass registers with `_register_density_guess`.
It is a function on the grid, and a trajectory in a problem with a time
dimension, which lists it in `_trajectories`. A solver starts from it, so
a solve from the density of a nearby problem is a warm start, and the
guess stays an input of the problem (lesson L37 of Optora).
"""

import itertools
import math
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
from meanflux.core.precision import working_dtype


class _NodeProblem(nn.Module):
    """Hamiltonian, costs, grid, coefficients and network of the nodes.

    A subclass registers its own tensors after `__init__` and then calls
    `_check`.
    """

    demand: torch.Tensor
    volatility: torch.Tensor
    fill_factor: torch.Tensor
    population_weight: torch.Tensor
    density_guess: torch.Tensor | None
    coupling_cost: CouplingCost | None
    network: SupplyNetwork | None

    def __init__(
        self,
        *,
        hamiltonian: Hamiltonian,
        grid: Grid,
        demand: torch.Tensor | float,
        volatility: torch.Tensor | float,
        coupling_cost: CouplingCost | None,
        fill_factor: torch.Tensor | float,
        network: SupplyNetwork | None,
        population_weight: torch.Tensor | float,
        rationing: bool,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        """Register the data of the nodes, Python numbers in `dtype` on `device`.

        Raises:
            TypeError: If the Hamiltonian, the grid, the coupling cost or
                the network has the wrong type, `rationing` is not a bool,
                or a coefficient is neither a tensor nor a real number.
            ValueError: If the network is on another device than `device`,
                or a Python number is not finite.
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
        if network is not None and not isinstance(network, SupplyNetwork):
            raise TypeError(
                "Expected network to be a SupplyNetwork or None, "
                f"got {type(network).__name__}."
            )
        if not isinstance(rationing, bool):
            raise TypeError(
                f"Expected rationing to be a bool, got {type(rationing).__name__}."
            )
        if network is not None and network.edge_index.device != device:
            raise ValueError(
                f"Expected the network on {device}, got {network.edge_index.device}."
            )
        self.hamiltonian = hamiltonian
        self.coupling_cost = coupling_cost
        self.network = network
        self.grid = grid
        self.rationing = rationing
        for name, coefficient in (
            ("demand", demand),
            ("volatility", volatility),
            ("fill_factor", fill_factor),
            ("population_weight", population_weight),
        ):
            register_coefficient(self, name, coefficient, device=device, dtype=dtype)

    @property
    def num_nodes(self) -> int:
        """Number of nodes `V`, of the network or of the tensors without one."""
        if self.network is not None:
            return self.network.num_nodes
        return self._num_independent_nodes()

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
            **{
                name: tensor.shape[:-3] for name, tensor in self._trajectories().items()
            },
        }

    def _broadcast_tensors(self) -> dict[str, torch.Tensor]:
        """Return every batched tensor broadcast to `batch_shape`, as views.

        The keys are those of `named_parameters` and `named_buffers`, the
        form that `torch.func.functional_call` takes. Tensors without a
        batch shape broadcast against any selection of the batch and are
        left out.
        """
        batch_shape = self.batch_shape
        tensors = self._tensors()
        return {
            name: tensors[name].expand(*batch_shape, *tensors[name].shape[len(shape) :])
            for name, shape in self._batch_shapes().items()
            if shape
        }

    def _scenario_tensors(self) -> dict[str, torch.Tensor]:
        """Return every batched tensor with its batch flattened to one dimension.

        The tensors of `_broadcast_tensors` with `batch_shape` flattened to
        a leading dimension of `batch_shape.numel()` scenarios, so that a
        slice of that dimension selects scenarios. A tensor that broadcasts
        over part of the batch is copied, which costs at most one function
        on the grid per scenario.
        """
        batch = len(self.batch_shape)
        return {
            name: tensor.reshape(self.batch_shape.numel(), *tensor.shape[batch:])
            for name, tensor in self._broadcast_tensors().items()
        }

    def _tensors_along(self, dim: int) -> dict[str, torch.Tensor]:
        """Return every batched tensor with the batch dimension `dim` first.

        The tensors of `_broadcast_tensors` with one batch dimension moved
        to the front, so that an index of that dimension selects one
        problem of a sequence of problems. Every tensor is a view.

        Args:
            dim: A batch dimension, in `[0, len(batch_shape))`.
        """
        return {
            name: tensor.movedim(dim, 0)
            for name, tensor in self._broadcast_tensors().items()
        }

    def _node_tensors(self, index: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return every tensor with a node dimension at the nodes of `index`.

        The node dimension is the last of a coefficient per node, the second
        to last of a path or a function on the grid, and the third to last
        of a trajectory. Scalars and functions on the grid without a node
        dimension broadcast over any selection and are left out. The keys
        are those of `named_parameters` and `named_buffers`, the form that
        `torch.func.functional_call` takes. Each selection is a copy of the
        selected nodes only.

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
        for name, tensor in self._trajectories().items():
            selected[name] = tensor.index_select(-3, index)
        return selected

    def extra_repr(self) -> str:
        """Show the grid, and with a network whether it rations."""
        if self.network is None:
            return f"grid={self.grid!r}"
        return f"grid={self.grid!r}, rationing={self.rationing}"

    def _num_independent_nodes(self) -> int:
        """Return the number of nodes of a problem without a network.

        The common size of the node dimension of the coefficients per node,
        and one when all of them are scalars.
        """
        sizes = [
            tensor.shape[-1] for tensor in self._per_node().values() if tensor.dim() > 0
        ]
        return max(sizes, default=1)

    def _per_node(self) -> dict[str, torch.Tensor]:
        """Return the coefficients per node, those of the submodules included.

        The paths in time are left out, and so is the network, which holds
        integer indices and no coefficient.
        """
        paths = self._paths()
        tensors = {
            name: getattr(self, name)
            for name in ("demand", "volatility", "fill_factor", "population_weight")
            if name not in paths
        }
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
        """Return the functions on the grid, in the base the guess of the density.

        A problem with a time dimension overrides it and lists its guess
        among the trajectories.
        """
        return self._guess()

    def _trajectories(self) -> dict[str, torch.Tensor]:
        """Return the trajectories, none in the base."""
        return {}

    def _num_time_points(self) -> int:
        """Return the size of the time dimension of a trajectory."""
        return 1

    def _tensors(self) -> dict[str, torch.Tensor]:
        """Return every tensor of the problem and its submodules but the network."""
        return self._per_node() | self._paths() | self._on_grid() | self._trajectories()

    def _register_density_guess(self, density_guess: torch.Tensor | None) -> None:
        """Register the guess of the density, as a parameter or a buffer.

        Raises:
            TypeError: If `density_guess` is neither a tensor nor `None`.
        """
        if density_guess is None:
            self.register_buffer("density_guess", None)
            return
        if not isinstance(density_guess, torch.Tensor):
            raise TypeError(
                "Expected density_guess to be a Tensor or None, "
                f"got {type(density_guess).__name__}."
            )
        register_coefficient(
            self, "density_guess", density_guess, device=None, dtype=None
        )

    def _guess(self) -> dict[str, torch.Tensor]:
        """Return the guess of the density by its name, empty without one."""
        guess = self.density_guess
        return {} if guess is None else {"density_guess": guess}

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
        trajectories = self._trajectories()
        check_dtype_and_device(per_node | paths | on_grid | trajectories)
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
        points = self._num_time_points()
        for name, tensor in trajectories.items():
            if tensor.dim() < 3 or tensor.shape[-3:] != (nodes, points, size):
                raise ValueError(
                    f"Expected {name} of shape (*batch, {nodes}, {points}, "
                    f"{size}), got {tuple(tensor.shape)}."
                )
        try:
            torch.broadcast_shapes(*self._batch_shapes().values())
        except RuntimeError as error:
            raise ValueError(f"Batch shapes do not broadcast: {error}") from error
        if validate:
            self._check_values(per_node | paths | on_grid | trajectories)
            self._check_densities(self._guess())

    def _check_values(self, tensors: Mapping[str, torch.Tensor]) -> None:
        """Check the values of the tensors, which reads them on the host.

        Raises:
            ValueError: If the demand or the volatility is negative, the
                population weight is not positive, the fill factor is not in
                $[0, 1]$, or a value is not finite.
        """
        check_values(
            tensors,
            positive=("population_weight",),
            nonnegative=("demand", "volatility"),
            unit_interval=("fill_factor",),
        )

    def _check_densities(self, densities: Mapping[str, torch.Tensor]) -> None:
        r"""Check that densities are nonnegative and of mass one.

        The mass is $h \sum_i m_i$, the midpoint rule of
        `meanflux.numerics.midpoint`, which `core` does not import, and it
        must be one within the square root of the machine epsilon of the
        dtype, at every time point of a trajectory.

        Raises:
            ValueError: If a density has a negative or non-finite value, or
                a mass other than one.
        """
        check_values(densities, nonnegative=tuple(densities))
        for name, density in densities.items():
            mass = density.to(working_dtype(density)).sum(dim=-1) * self.grid.spacing
            tol = math.sqrt(torch.finfo(density.dtype).eps)
            if not bool(((mass - 1.0).abs() <= tol).all()):
                raise ValueError(
                    f"Expected {name} of mass 1 within {tol:.1e}, "
                    "as the midpoint rule integrates it."
                )
