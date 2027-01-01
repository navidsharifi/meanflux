r"""Block Gauss-Seidel sweeps over the levels of a supply network.

In a network the nodes of a `meanflux.core.FiniteHorizonProblem` are
coupled in two directions. The orders of the customers of a node add to its
demand, and with rationing the stockouts of its supplier lower its fill
factor. In the discrete system the demand of node $v$ at step $n$ is

$$
D_v^n = d_v^n + \sum_{w \in C(v)} \kappa_w \, h \sum_i q^n_{w,i} \, m^{n+1}_{w,i} ,
$$

where $d_v$ is the demand given to the problem and $q^n_w$ the order rate at
the central difference of $u^n_w$, the discrete aggregate of the mean field
games of controls of Achdou and Kobeissi (2021). The fill factor of a node
$w$ with supplier $s(w)$ is

$$
\varphi_w^n = \varphi_w^{0,n} \big(1 - \pi(m^{n+1}_{s(w)})\big) ,
\qquad \pi(m) = \int_{-\infty}^0 m \, dx ,
$$

where $\varphi^0$ is the fill factor given to the problem, and
$\varphi_w^n = \varphi_w^{0,n}$ at the root and without rationing. Both
couplings read the density at $t_{n+1}$, as the HJB step from $t_{n+1}$ to
$t_n$ reads the coupling cost (Achdou and Capuzzo-Dolcetta, 2010). The sum
is `meanflux.SupplyNetwork.sum_customers` and the stockout probability
$\pi$ is `meanflux.numerics.lower_partial_moment` at zero, so the demand
and the fill factor agree with `meanflux.coupling.order_flow` and
`meanflux.coupling.fill_factor`.

The nodes of a `meanflux.core.ErgodicProblem` are coupled in the same way
in the stationary regime, where nothing depends on time,

$$
D_v = d_v + \sum_{w \in C(v)} \kappa_w \, h \sum_i q_{w,i} \, m_{w,i} ,
\qquad \varphi_w = \varphi_w^0 \big(1 - \pi(m_{s(w)})\big) ,
$$

with the stationary density $m_w$ and the order rate $q_w$ of the relative
value of node $w$. The solver handles a stationary solution as a trajectory
of one time point, so both problems share one iteration.

The nodes of one level of the tree are not coupled to each other, so a
level is a problem of independent nodes, which the node solver solves in
one call. A sweep runs from the deepest level to the root. Each level is
solved with the orders of its customers, solved earlier in the same sweep,
and the stockouts of its suppliers from the previous sweep. The first
sweep takes the stockouts of the `density_guess` of the problem, and
without a guess it uses the given fill factor, as if no supplier ran out
of stock. Without rationing the system is triangular and the first sweep
solves it exactly (proposal, section 5). With rationing the sweeps repeat,
a nonlinear block Gauss-Seidel iteration whose blocks are the levels.

After a sweep the demand of every node matches the orders of its
customers, since each customer is solved before its supplier, so the fill
factor is the only coupling left unsolved. The residual of a scenario is
the largest change of its fill factor over the sweep, over every node and
time point, and $+\infty$ when the node solver has not converged on one of
the levels. Convergence is tracked per scenario with
`meanflux.core.ConvergenceStatus`, and a converged scenario is frozen.

A sweep costs one solve of every node, in as many calls of the node solver
as the network has levels, each started as the node solver starts, from
the guess of the problem when it has one. The solver holds the outputs of
the current and of the previous sweep on top of the peak of one level
solve, and two more fields for a moment while the outputs of the levels
are put in the order of the nodes. Over a finite
horizon a field is a trajectory of shape `(*batch, V, Nt + 1, Nx)` and a
sweep has three, so the solver holds six of them and eight for a moment.

References:
    Y. Achdou and Z. Kobeissi (2021). Mean field games of controls: finite
    difference approximations. *Mathematics in Engineering*, 3(3), 1-35.

    Y. Achdou and I. Capuzzo-Dolcetta (2010). Mean field games: numerical
    methods. *SIAM Journal on Numerical Analysis*, 48(3), 1136-1162.
"""

import dataclasses
import math
from typing import Literal, TypeVar

import torch

from meanflux.core._validation import positive_float, validate_count
from meanflux.core.convergence import ConvergenceStatus
from meanflux.core.ergodic import ErgodicProblem, ErgodicResult
from meanflux.core.finite_horizon import FiniteHorizonProblem, FiniteHorizonResult
from meanflux.core.grid import Grid
from meanflux.core.network import SupplyNetwork
from meanflux.core.precision import working_dtype
from meanflux.core.solver_base import Solver
from meanflux.numerics.quadrature import lower_partial_moment
from meanflux.solvers._problem_adapter import _ProblemAdapter
from meanflux.solvers._relaxation import aitken_relaxation, validate_relaxation

__all__ = ["GaussSeidelSolver"]

_ProblemT = TypeVar("_ProblemT", FiniteHorizonProblem, ErgodicProblem)
_ResultT = TypeVar("_ResultT", FiniteHorizonResult, ErgodicResult)


class GaussSeidelSolver(Solver[_ProblemT, _ResultT]):
    r"""Block Gauss-Seidel sweeps over the levels of a supply network.

    The algorithm of the module description. The solver holds the node
    solver and Python options only, and it solves the problems that its
    node solver solves. One sweep costs a solve of every node, so by
    default it reads the convergence flags on the host after every sweep,
    one synchronisation each, on top of those of the node solver.

    Args:
        solver: Solver of independent nodes, `meanflux.FixedPointSolver`
            for a `meanflux.core.FiniteHorizonProblem` and
            `meanflux.ErgodicSolver` for a `meanflux.core.ErgodicProblem`.
            Its tolerance applies to the equations of every node.
        relaxation: Weight in $(0, 1]$ of the newly implied fill factor
            in the next sweep. The default takes the full update.
        acceleration: With `"aitken"`, start at `relaxation` and adapt the
            weight per scenario from successive fill factor gaps, in
            $[0.01, 1]$. With `None` the weight stays fixed. Neither option
            affects the residual test or a solve without rationing.
        max_iter: Maximum number of sweeps, at least 1.
        tol: Positive tolerance on the change of the fill factor over a
            sweep.
        check_interval: Number of sweeps between two host reads of the
            convergence flags, at least 1. The result does not depend on it.

    Raises:
        TypeError: If `solver` is not a `meanflux.core.Solver`, or an option
            is not a Python number of the right kind.
        ValueError: If an option is out of range.

    Example:
        A serial chain in which a factory supplies a wholesaler, which
        supplies a retailer that faces the demand.

        >>> import torch
        >>> from meanflux import (
        ...     FiniteHorizonProblem, FixedPointSolver, GaussSeidelSolver, Grid,
        ...     OrderRateHamiltonian, SupplyNetwork, TimeGrid,
        ... )
        >>> grid = Grid(lower=-4.0, upper=8.0, size=61)
        >>> points = grid.points(dtype=torch.float64)
        >>> density = torch.exp(-0.5 * (points - 2.0) ** 2)
        >>> density = density / (grid.spacing * density.sum())
        >>> problem = FiniteHorizonProblem(
        ...     hamiltonian=OrderRateHamiltonian(1.0, 0.1, 1.0, dtype=torch.float64),
        ...     grid=grid,
        ...     time_grid=TimeGrid(horizon=2.0, steps=20),
        ...     demand=torch.tensor([[0.0], [0.0], [1.0]], dtype=torch.float64),
        ...     volatility=0.5,
        ...     initial_density=density,
        ...     network=SupplyNetwork.serial(3),
        ... )
        >>> solver = GaussSeidelSolver(FixedPointSolver(tol=1e-10), tol=1e-10)
        >>> result = solver.solve(problem)
        >>> bool(result.status.converged)
        True
        >>> result.density.shape
        torch.Size([3, 21, 61])

        The stationary regime of the same chain, with the long-run average
        cost of a firm at every node.

        >>> from meanflux import ErgodicProblem, ErgodicSolver
        >>> stationary = ErgodicProblem(
        ...     hamiltonian=OrderRateHamiltonian(1.0, 0.1, 1.0, dtype=torch.float64),
        ...     grid=grid,
        ...     demand=torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64),
        ...     volatility=0.5,
        ...     network=SupplyNetwork.serial(3),
        ... )
        >>> solver = GaussSeidelSolver(ErgodicSolver(tol=1e-10), tol=1e-10)
        >>> result = solver.solve(stationary)
        >>> bool(result.status.converged)
        True
        >>> result.ergodic_constant.shape
        torch.Size([3])
    """

    solver: Solver[_ProblemT, _ResultT]

    def __init__(
        self,
        solver: Solver[_ProblemT, _ResultT],
        *,
        relaxation: float = 1.0,
        acceleration: Literal["aitken"] | None = None,
        max_iter: int = 50,
        tol: float = 1e-8,
        check_interval: int = 1,
    ) -> None:
        """Check and store the node solver and the options."""
        super().__init__()
        if not isinstance(solver, Solver):
            raise TypeError(
                f"Expected solver to be a Solver, got {type(solver).__name__}."
            )
        for name, count in (("max_iter", max_iter), ("check_interval", check_interval)):
            validate_count(count, name, minimum=1)
        self.relaxation = validate_relaxation(relaxation, acceleration)
        self.acceleration = acceleration
        self.solver = solver
        self.max_iter = max_iter
        self.tol = positive_float(tol, "tol")
        self.check_interval = check_interval

    def extra_repr(self) -> str:
        """Show the options."""
        return (
            f"relaxation={self.relaxation}, acceleration={self.acceleration!r}, "
            f"max_iter={self.max_iter}, tol={self.tol}, "
            f"check_interval={self.check_interval}"
        )

    def forward(self, problem: _ProblemT) -> _ResultT:
        """Solve the discrete system of the network of `problem`.

        Args:
            problem: The game of the nodes of a network, over a finite
                horizon or ergodic.

        Returns:
            The result of the node solver for every node, in the dtype of
            the problem: the value function, the density and the order rate
            at every time point, shape `(*batch, V, Nt + 1, Nx)`, or their
            stationary counterparts, shape `(*batch, V, Nx)`, with the
            ergodic constants, shape `(*batch, V)`. The convergence status
            per scenario counts sweeps.

        Raises:
            TypeError: If `problem` is neither a `FiniteHorizonProblem` nor
                an `ErgodicProblem`.
            ValueError: If `problem` has no network.
        """
        if not isinstance(problem, (FiniteHorizonProblem, ErgodicProblem)):
            raise TypeError(
                "Expected problem to be a FiniteHorizonProblem or an "
                f"ErgodicProblem, got {type(problem).__name__}."
            )
        network = problem.network
        if network is None:
            raise ValueError(
                "GaussSeidelSolver solves a network, and the problem has none. "
                "Solve independent nodes with the node solver itself."
            )
        work = working_dtype(problem.volatility)
        batch_shape: torch.Size = problem.batch_shape
        shape = (*batch_shape, _num_time_points(problem), network.num_nodes)
        guess = problem.density_guess
        if guess is None:
            stockouts = problem.volatility.new_zeros(shape, dtype=work)
        else:
            if isinstance(problem, ErgodicProblem):
                guess = guess.unsqueeze(-2)
            stockouts = _stockouts(guess.to(work), grid=problem.grid).expand(shape)
        status = ConvergenceStatus.start(
            problem.volatility.new_full(batch_shape, math.inf, dtype=work),
            tol=self.tol,
        )
        adapter = _ProblemAdapter(problem._independent_nodes())
        levels = _levels(network)
        # Position of every node among the nodes of the levels, deepest first.
        placement = torch.argsort(torch.cat(levels[::-1]))
        previous_change = None
        weight = (
            stockouts.new_full(batch_shape, self.relaxation)
            if problem.rationing and self.acceleration == "aitken"
            else None
        )
        solution: _ResultT | None = None
        for iteration in range(self.max_iter):
            swept, swept_stockouts, solved = self._sweep(
                adapter, problem, levels, placement, stockouts
            )
            if problem.rationing:
                # The fill factor is linear in the stockouts of the suppliers.
                change = _time_by_node(
                    problem.fill_factor, problem
                ) * network.gather_supplier(swept_stockouts - stockouts)
                gap = change.abs().amax(dim=(-2, -1))
                # Mix only the input of the next sweep. A small step must
                # never hide a large mismatch in the current fill factors.
                if weight is not None:
                    if previous_change is not None:
                        weight = aitken_relaxation(previous_change, change, weight)
                    previous_change = change
                    swept_stockouts = torch.lerp(
                        stockouts, swept_stockouts, weight[..., None, None]
                    )
                elif self.relaxation != 1.0:
                    swept_stockouts = torch.lerp(
                        stockouts, swept_stockouts, self.relaxation
                    )
            else:
                gap = torch.zeros_like(status.residual)
            residual = torch.where(solved, gap, math.inf)
            solution = swept if solution is None else _freeze(status, solution, swept)
            stockouts = status.freeze(stockouts, swept_stockouts)
            status = status.update(residual, tol=self.tol)
            del swept, swept_stockouts
            if status.should_stop(iteration, check_interval=self.check_interval):
                break
        assert solution is not None
        return dataclasses.replace(solution, status=status)

    def _sweep(
        self,
        adapter: _ProblemAdapter[_ProblemT],
        problem: _ProblemT,
        levels: list[torch.Tensor],
        placement: torch.Tensor,
        stockouts: torch.Tensor,
    ) -> tuple[_ResultT, torch.Tensor, torch.Tensor]:
        """Solve every level once, from the deepest to the root.

        The outputs of the levels are concatenated and put in the order of
        the nodes out of place, so that under `torch.func.vmap` a level
        batched by the map may follow one that is not.

        Args:
            adapter: Holds the problem of the same nodes without the network.
            problem: The problem of the network.
            levels: Labels of the nodes of every level, the root first.
            placement: Position of every node among the nodes of the levels
                from the deepest to the root.
            stockouts: Stockout probability of every node from the previous
                sweep, shape `(*batch, T, V)` with `T` time points, one for
                an ergodic problem.

        Returns:
            The result of the node solver for every node, with the status
            of its last call, which is not read. Then the stockouts of the
            sweep, and whether the node solver converged on every level,
            per scenario.
        """
        network = problem.network
        assert network is not None
        nodes = adapter.problem
        dtype = problem.volatility.dtype
        supplied = torch.rsub(network.gather_supplier(stockouts), 1.0)
        orders = torch.zeros_like(stockouts)
        swept_stockouts = stockouts
        solved = torch.ones(
            stockouts.shape[:-2], dtype=torch.bool, device=stockouts.device
        )
        outputs: dict[str, list[torch.Tensor]] = {}
        for index in reversed(levels):
            tensors = nodes._node_tensors(index)
            flow = network.sum_customers(orders).index_select(-1, index)
            demand = tensors.get("demand", nodes.demand)
            tensors["demand"] = (demand + _node_input(flow, problem)).to(dtype)
            if problem.rationing:
                fill = tensors.get("fill_factor", nodes.fill_factor)
                supply = _node_input(supplied.index_select(-1, index), problem)
                tensors["fill_factor"] = (fill * supply).to(dtype)
            weight = tensors.get("population_weight", nodes.population_weight)
            result: _ResultT = torch.func.functional_call(
                adapter,
                {f"problem.{name}": tensor for name, tensor in tensors.items()},
                (self.solver.solve,),
            )
            level_orders, level_stockouts = _aggregates(result, grid=problem.grid)
            if weight.dim() > 0:
                weight = weight.unsqueeze(-2)
            orders = orders.index_copy(-1, index, weight * level_orders)
            swept_stockouts = swept_stockouts.index_copy(-1, index, level_stockouts)
            solved = solved & result.status.converged
            for name in _field_names(result):
                outputs.setdefault(name, []).append(getattr(result, name))
        # The node dimension follows the batch dimensions in every field.
        node_dim = solved.dim()
        fields = {}
        for name, parts in outputs.items():
            fields[name] = torch.cat(parts, dim=node_dim).index_select(
                node_dim, placement
            )
            # Each field is freed as soon as it is in place.
            parts.clear()
        swept = dataclasses.replace(result, status=result.status, **fields)
        return swept, swept_stockouts, solved


def _levels(network: SupplyNetwork) -> list[torch.Tensor]:
    """Return the labels of the nodes of every level, the root first.

    The customers in `edge_index` are ordered by level, so every level
    after the root is a contiguous slice, a view without a copy.
    """
    customers = network.edge_index[1]
    root = torch.full(
        (1,), network.root, dtype=customers.dtype, device=customers.device
    )
    levels = [root]
    start = 0
    for size in network.level_sizes[1:]:
        levels.append(customers[start : start + size])
        start += size
    return levels


def _field_names(result: FiniteHorizonResult | ErgodicResult) -> list[str]:
    """Return the names of the tensor fields of a result, the status left out."""
    return [
        field.name for field in dataclasses.fields(result) if field.name != "status"
    ]


def _freeze(
    status: ConvergenceStatus, previous: _ResultT, current: _ResultT
) -> _ResultT:
    """Return `previous` for the converged scenarios and `current` for the others."""
    fields = {
        name: status.freeze(getattr(previous, name), getattr(current, name))
        for name in _field_names(current)
    }
    return dataclasses.replace(current, status=current.status, **fields)


def _num_time_points(problem: FiniteHorizonProblem | ErgodicProblem) -> int:
    """Return the number of time points of the couplings, one if stationary."""
    if isinstance(problem, ErgodicProblem):
        return 1
    return problem.time_grid.size


def _node_input(
    values: torch.Tensor, problem: FiniteHorizonProblem | ErgodicProblem
) -> torch.Tensor:
    """Return values of shape `(*batch, T, n)` as a demand of `problem`.

    The demand and the fill factor of a finite-horizon problem are paths in
    time, shape `(*batch, n, T)`, and those of an ergodic problem are
    coefficients per node, shape `(*batch, n)`.
    """
    if isinstance(problem, ErgodicProblem):
        return values.squeeze(-2)
    return values.transpose(-1, -2)


def _time_by_node(
    values: torch.Tensor, problem: FiniteHorizonProblem | ErgodicProblem
) -> torch.Tensor:
    """Return a demand or a fill factor of `problem` as `(*batch, T, V)`.

    The inverse of `_node_input`. A scalar is returned as it is.
    """
    if values.dim() == 0:
        return values
    if isinstance(problem, ErgodicProblem):
        return values.unsqueeze(-2)
    return values.transpose(-1, -2)


def _aggregates(
    result: FiniteHorizonResult | ErgodicResult, *, grid: Grid
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Return the orders and the stockouts of nodes at every time point.

    Point $n$ pairs the order rate at $t_n$ with the density at $t_{n+1}$,
    and the last point pairs both at $T$, a value that the demand never
    reads. A stationary solution has that last point only.

    Args:
        result: Solution of `n` nodes, with an order rate and a density of
            shape `(*batch, n, Nt + 1, Nx)`, or `(*batch, n, Nx)` for a
            stationary one.
        grid: Grid of the inventory.

    Returns:
        The orders $h \sum_i q^n_i m^{n+1}_i$ of one firm and the stockout
        probability $\pi(m^{n+1})$ of `_stockouts`, both of shape
        `(*batch, T, n)` in the working dtype, with `T` the number of time
        points, one for a stationary solution.
    """
    work = working_dtype(result.density)
    rate, density = result.order_rate.to(work), result.density.to(work)
    if isinstance(result, ErgodicResult):
        rate, density = rate.unsqueeze(-2), density.unsqueeze(-2)
    later = (density[..., 1:, :], density[..., -1:, :])
    earlier = (rate[..., :-1, :], rate[..., -1:, :])
    orders = torch.cat(
        [
            (left.unsqueeze(-2) @ right.unsqueeze(-1))[..., 0, 0]
            for left, right in zip(earlier, later, strict=True)
        ],
        dim=-1,
    )
    return (orders * grid.spacing).transpose(-1, -2), _stockouts(density, grid=grid)


def _stockouts(density: torch.Tensor, *, grid: Grid) -> torch.Tensor:
    r"""Return the stockout probability that the fill factor of every time point reads.

    Point $n$ is $\pi(m^{n+1})$ and the last point $\pi(m^{N_t})$, as in
    `_aggregates`.

    Args:
        density: Density of nodes, shape `(*batch, n, T, Nx)` or `(T, Nx)`.
        grid: Grid of the inventory.

    Returns:
        The stockout probabilities, shape `(*batch, T, n)`, or `(T, 1)` for
        a density without a node dimension.
    """
    stockouts = lower_partial_moment(density, 0.0, grid=grid)
    stockouts = torch.cat([stockouts[..., 1:], stockouts[..., -1:]], dim=-1)
    if stockouts.dim() == 1:
        return stockouts.unsqueeze(-1)
    return stockouts.transpose(-1, -2)
