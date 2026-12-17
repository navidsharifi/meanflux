r"""Damped fixed-point iteration for the finite-horizon mean field game.

The equilibrium of `meanflux.core.FiniteHorizonProblem` is a fixed point of
the map $\Phi$ that takes a density trajectory $m$ to the density of the
firms that respond optimally to it. One evaluation of $\Phi$ is a backward
sweep of `meanflux.numerics.hjb_step`, which gives the value function $u$
for the coupling cost $f(x, m)$, followed by a forward sweep of
`meanflux.numerics.fokker_planck_step` under the drifts of $u$.
`FixedPointSolver` iterates

$$
m_{k+1} = (1 - \omega) \, m_k + \omega \, \Phi(m_k) ,
$$

with the relaxation $\omega \in (0, 1]$. With $\omega = 1$ this is the
plain Picard iteration. A smaller $\omega$ damps the iteration, which
helps when $\Phi$ is not a contraction, for example when the coupling cost
is not monotone and firms herd towards their peers.

The relaxation that a game needs depends on its coupling cost and on the
grids. For a strong local coupling it shrinks as the congestion cost grows
and as the grids are refined. With `acceleration="aitken"` the solver
chooses it for every scenario and iteration by Aitken's $\Delta^2$ rule in
the vector form of Irons and Tuck (1969), the dynamic relaxation of
Küttler and Wall (2008). With the gap $r_k = \Phi(m_k) - m_k$ of the
iterate, the update $m_{k+1} = m_k + \omega_k r_k$ is followed by

$$
\omega_{k+1} = - \omega_k \,
\frac{\langle r_k , \, r_{k+1} - r_k \rangle}{\lVert r_{k+1} - r_k \rVert^2} ,
$$

the relaxation that would cancel the gap if $\Phi$ were affine along the
last step, with the inner product over the nodes, the time points and the
grid of one scenario. The value is kept in $[10^{-2}, 1]$, so every
iterate is a convex combination of densities and stays a nonnegative
density of mass one. The first iteration uses `relaxation`. The rule
needs no residual evaluation of its own and one more trajectory of
memory, the gap.

The discrete system is that of Achdou and Capuzzo-Dolcetta (2010). The HJB
step from $t_{n+1}$ to $t_n$ reads the coupling cost at the density of the
later time,

$$
\frac{u^n_i - u^{n+1}_i}{\Delta t} - \nu \, (\Delta_h u^n)_i
+ g\big((D^+ u^n)_i, (D^- u^n)_i\big) = \bar\ell_i + f_i(m^{n+1}) ,
$$

and the FP step is the adjoint of the HJB step linearised at $u^n$,
$(m^{n+1} - m^n) / \Delta t = A_n^\top m^{n+1}$. With this pairing the
discrete system keeps the duality of the continuous one, which gives
uniqueness for a monotone coupling and which the implicit gradients of
MeanFlux will use.

Each iterate is a pair $(u_k, m_k)$ with $u_k$ the HJB solution for $m_k$.
The solver stops on the residual of the whole discrete system at that
pair, the largest absolute value of the two equations above over all grid
points and time steps, both in units per time. The residual needs no time
loop, since it only applies operators, so it costs a few dozen tensor
operations per iteration. Convergence is tracked per scenario with
`meanflux.core.ConvergenceStatus`, and a converged scenario is frozen, so a
batched solve returns what each scenario returns alone.

A solve of $B$ scenarios holds at its peak about 12.5 trajectories of
shape `(B, 1, Nt + 1, Nx)`. With `chunk_size` $c$ the solver flattens the
batch and solves $c$ scenarios at a time, writing each chunk into the
three output trajectories. The peak then falls to about $3 B + 12.5 c$
trajectories of one scenario, and each chunk stops on its own flags. The
number of tensor operations grows with the number of chunks, so on a GPU
the largest chunk that fits in memory is the fastest.

On a GPU a small solve is bound by kernel launches. Between two host reads
of the flags the iterations have no Python branch on tensor values, so with
`cuda_graph` the solver captures one block of `check_interval` iterations
as a CUDA graph and replays it, one launch per block. The graph reads and
writes the pair and the status in place. Its private memory pool holds the
temporaries of one block until the solve returns, and the peak of allocated
memory stays that of the eager solve. A capture costs about as much host
time as the eager block it stands for, so the graph pays off from its
second replay on.
`torch.cuda.graph` synchronises the device once per capture, right after a
checkpoint has waited for it, and with `chunk_size` every chunk captures
its own graph. Under capture the tridiagonal solver picks its own number
of reduction levels, so the result differs from the eager one by rounding
only.

References:
    Y. Achdou and I. Capuzzo-Dolcetta (2010). Mean field games: numerical
    methods. *SIAM Journal on Numerical Analysis*, 48(3), 1136-1162.

    Y. Achdou and M. Laurière (2020). Mean field games and applications:
    numerical aspects. In *Mean Field Games*, Lecture Notes in Mathematics
    2281, 249-307. Springer.

    B. M. Irons and R. C. Tuck (1969). A version of the Aitken accelerator
    for computer iteration. *International Journal for Numerical Methods in
    Engineering*, 1(3), 275-277.

    U. Küttler and W. A. Wall (2008). Fixed-point fluid-structure
    interaction solvers with dynamic relaxation. *Computational Mechanics*,
    43, 61-72.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Literal

import torch
from torch import nn

from meanflux.core._transforms import transform_active
from meanflux.core._validation import positive_float, validate_count
from meanflux.core.convergence import ConvergenceStatus
from meanflux.core.finite_horizon import FiniteHorizonProblem, FiniteHorizonResult
from meanflux.core.precision import working_dtype
from meanflux.core.solver_base import Solver
from meanflux.numerics._tridiagonal_product import transposed_product
from meanflux.numerics.operators import one_sided_differences, upwind_generator
from meanflux.numerics.time_steps import fokker_planck_step, hjb_step

__all__ = ["FixedPointSolver"]

# Dimensions of a time-first equation reduced to one residual per scenario:
# time, node and grid.
_REDUCED_DIMS = (0, -2, -1)
# Dimensions of a trajectory that belong to one scenario: node, time and grid.
_SCENARIO_DIMS = (-3, -2, -1)
# Smallest relaxation that Aitken's rule may choose.
_MIN_RELAXATION = 1e-2

# An iteration maps its state and the status to the next state. The state
# starts with the value function and the density.
_State = tuple[torch.Tensor, ...]
_Iteration = Callable[..., _State]


class FixedPointSolver(Solver[FiniteHorizonProblem, FiniteHorizonResult]):
    r"""Damped fixed-point iteration on the density of a finite-horizon game.

    The algorithm of the module description. The solver holds Python
    options only. One iteration costs a backward and a forward sweep of the
    time grid, thousands of tensor operations, so by default it reads the
    convergence flags on the host after every iteration, one
    synchronisation each.

    The first iterate takes the initial density at every time point. A
    scenario that has not converged after `max_iter` iterations is returned
    as it is, with `status.converged` false.

    Args:
        relaxation: Weight $\omega \in (0, 1]$ of the new density in each
            update. 1 is the plain Picard iteration.
        acceleration: `None` for the fixed `relaxation`, or `"aitken"` to
            choose the relaxation of every scenario and iteration by
            Aitken's rule (see the module description). The first iteration
            then uses `relaxation`, and the later ones a value in
            $[10^{-2}, 1]$.
        max_iter: Maximum number of iterations, at least 1.
        tol: Positive tolerance on the residual of the discrete system.
        check_interval: Number of iterations between two host reads of the
            convergence flags, at least 1. The result does not depend on it.
        newton_iterations: Newton iterations of each implicit HJB step, at
            least 1 (see `meanflux.numerics.hjb_step`).
        chunk_size: Number of scenarios solved at a time, at least 1, or
            `None` to solve the whole batch at once. The result does not
            depend on it beyond rounding, and the convergence flags are read
            once per checkpoint of each chunk.
        cuda_graph: Whether to capture the `check_interval` iterations
            between two checkpoints once as a CUDA graph and replay it for
            every later full block. The first block runs eagerly, as the warm-up
            that PyTorch asks for before a capture, and so does a last block
            shorter than `check_interval`. The graph is used on a CUDA device
            only, and not when autograd records the solve or a `torch.func`
            transform wraps it. The solver then runs eagerly, so the option
            never changes what a solve can do. The result equals the eager
            one up to rounding (see the module description).

    Raises:
        TypeError: If an option is not a Python number or bool of the right
            kind.
        ValueError: If an option is out of range.

    Example:
        A linear-quadratic game in which every firm tracks half the mean
        inventory of its peers.

        >>> import torch
        >>> from meanflux import (
        ...     FiniteHorizonProblem, FixedPointSolver, Grid,
        ...     LinearQuadraticHamiltonian, MeanTargetCouplingCost, TimeGrid,
        ... )
        >>> grid = Grid(lower=-4.0, upper=6.0, size=101)
        >>> points = grid.points(dtype=torch.float64)
        >>> density = torch.exp(-2.0 * (points - 1.0) ** 2)
        >>> density = density / (grid.spacing * density.sum())
        >>> problem = FiniteHorizonProblem(
        ...     hamiltonian=LinearQuadraticHamiltonian(
        ...         1.0, 1.0, 2.0, dtype=torch.float64
        ...     ),
        ...     grid=grid,
        ...     time_grid=TimeGrid(horizon=1.0, steps=20),
        ...     demand=0.5,
        ...     volatility=0.5,
        ...     initial_density=density,
        ...     coupling_cost=MeanTargetCouplingCost(1.0, 0.5, dtype=torch.float64),
        ... )
        >>> result = FixedPointSolver(tol=1e-10).solve(problem)
        >>> bool(result.status.converged)
        True
        >>> result.density.shape
        torch.Size([1, 21, 101])
    """

    def __init__(
        self,
        *,
        relaxation: float = 1.0,
        acceleration: Literal["aitken"] | None = None,
        max_iter: int = 200,
        tol: float = 1e-8,
        check_interval: int = 1,
        newton_iterations: int = 4,
        chunk_size: int | None = None,
        cuda_graph: bool = False,
    ) -> None:
        """Check and store the options."""
        super().__init__()
        relaxation = positive_float(relaxation, "relaxation")
        if relaxation > 1.0:
            raise ValueError(f"Expected relaxation in (0, 1], got {relaxation}.")
        if acceleration is not None and not isinstance(acceleration, str):
            raise TypeError(
                "Expected acceleration to be a str or None, "
                f"got {type(acceleration).__name__}."
            )
        if acceleration not in (None, "aitken"):
            raise ValueError(
                f"Expected acceleration to be None or 'aitken', got {acceleration!r}."
            )
        for name, count in (
            ("max_iter", max_iter),
            ("check_interval", check_interval),
            ("newton_iterations", newton_iterations),
        ):
            validate_count(count, name, minimum=1)
        if chunk_size is not None:
            validate_count(chunk_size, "chunk_size", minimum=1)
        if not isinstance(cuda_graph, bool):
            raise TypeError(
                f"Expected cuda_graph to be a bool, got {type(cuda_graph).__name__}."
            )
        self.relaxation = relaxation
        self.acceleration = acceleration
        self.max_iter = max_iter
        self.tol = positive_float(tol, "tol")
        self.check_interval = check_interval
        self.newton_iterations = newton_iterations
        self.chunk_size = chunk_size
        self.cuda_graph = cuda_graph

    def extra_repr(self) -> str:
        """Show the options."""
        return (
            f"relaxation={self.relaxation}, acceleration={self.acceleration!r}, "
            f"max_iter={self.max_iter}, "
            f"tol={self.tol}, check_interval={self.check_interval}, "
            f"newton_iterations={self.newton_iterations}, "
            f"chunk_size={self.chunk_size}, cuda_graph={self.cuda_graph}"
        )

    def forward(self, problem: FiniteHorizonProblem) -> FiniteHorizonResult:
        """Solve the discrete system of `problem`.

        Args:
            problem: The finite-horizon game to solve.

        Returns:
            The value function, the density and the order rate at every time
            point, shape `(*batch, 1, Nt + 1, Nx)` in the dtype of the
            problem, and the convergence status per scenario.

        Raises:
            TypeError: If `problem` is not a `FiniteHorizonProblem`.
        """
        if not isinstance(problem, FiniteHorizonProblem):
            raise TypeError(
                "Expected problem to be a FiniteHorizonProblem, "
                f"got {type(problem).__name__}."
            )
        scenarios = problem.batch_shape.numel()
        if self.chunk_size is None or scenarios <= self.chunk_size:
            return self._solve(problem)
        return self._solve_in_chunks(problem, self.chunk_size)

    def _solve_in_chunks(
        self, problem: FiniteHorizonProblem, chunk_size: int
    ) -> FiniteHorizonResult:
        """Solve `chunk_size` scenarios of the flattened batch at a time.

        Each chunk is solved under `torch.func.functional_call` with the
        slices of the batched tensors of the problem, those of its
        Hamiltonian and coupling cost included, and is written into its
        slice of the outputs. The outputs are allocated from the first
        chunk, so they are batched as the chunks are under `torch.func.vmap`.
        """
        batch_shape = problem.batch_shape
        scenarios = batch_shape.numel()
        tensors = problem._scenario_tensors()
        adapter = _ProblemAdapter(problem)
        outputs: list[torch.Tensor] = []
        statuses: list[ConvergenceStatus] = []
        for start in range(0, scenarios, chunk_size):
            chunk: FiniteHorizonResult = torch.func.functional_call(
                adapter,
                {
                    f"problem.{name}": tensor[start : start + chunk_size]
                    for name, tensor in tensors.items()
                },
                (self._solve,),
            )
            fields = (chunk.value, chunk.density, chunk.order_rate)
            if not outputs:
                outputs = [
                    field.new_empty((scenarios, *field.shape[1:])) for field in fields
                ]
            for output, field in zip(outputs, fields, strict=True):
                output[start : start + chunk_size] = field
            statuses.append(chunk.status)
            # Freed before the next chunk is solved, not after.
            del chunk, fields
        value, density, order_rate = (
            output.reshape(*batch_shape, *output.shape[1:]) for output in outputs
        )
        return FiniteHorizonResult(
            value=value,
            density=density,
            order_rate=order_rate,
            status=ConvergenceStatus(
                converged=_concatenate(statuses, "converged", batch_shape),
                num_iterations=_concatenate(statuses, "num_iterations", batch_shape),
                residual=_concatenate(statuses, "residual", batch_shape),
            ),
        )

    def _solve(self, problem: FiniteHorizonProblem) -> FiniteHorizonResult:
        """Solve every scenario of `problem` at once.

        The iterations run in blocks of `check_interval`, each followed by a
        checkpoint. With `cuda_graph`, the second full block is captured and
        every later full block is a replay of that graph.
        """
        scheme = _Scheme.of(problem, newton_iterations=self.newton_iterations)
        density = scheme.initial.unsqueeze(-2).expand(scheme.trajectory_shape)
        value = scheme.hjb_sweep(scheme.cost(density))
        status = ConvergenceStatus.start(scheme.residual(value, density), tol=self.tol)
        iteration, state = self._iteration(scheme, value, density)
        del value, density
        graph: torch.cuda.CUDAGraph | None = None
        for start in range(0, self.max_iter, self.check_interval):
            count = min(self.check_interval, self.max_iter - start)
            full = count == self.check_interval
            if graph is None and full and start > 0 and self._captures(*state[:2]):
                graph = self._capture(scheme, iteration, state, status)
            if graph is not None and full:
                graph.replay()
            else:
                for _ in range(count):
                    state = iteration(*state, status)
                    status = status.update(scheme.residual(*state[:2]), tol=self.tol)
            if status.should_stop(
                start + count - 1, check_interval=self.check_interval
            ):
                break
        value, density = state[:2]
        dtype = problem.initial_density.dtype
        return FiniteHorizonResult(
            value=value.to(dtype),
            density=density.to(dtype),
            order_rate=scheme.order_rate(value).to(dtype),
            status=status,
        )

    def _iteration(
        self, scheme: "_Scheme", value: torch.Tensor, density: torch.Tensor
    ) -> tuple[_Iteration, _State]:
        """Return the iteration of the options and its state at the first pair.

        The state is the pair, and with Aitken's rule also the gap of the
        pair and the relaxation of each scenario.
        """
        if self.acceleration is None:
            return partial(scheme.iterate, relaxation=self.relaxation), (value, density)
        relaxation = value.new_full(value.shape[:-3], self.relaxation)
        return scheme.iterate_with_aitken, (
            value,
            density,
            scheme.gap(value, density),
            relaxation,
        )

    def _captures(self, value: torch.Tensor, density: torch.Tensor) -> bool:
        """Tell from metadata whether the iterations can be captured.

        A graph replays kernels only, so it is not used when autograd records
        the iterations or a `torch.func` transform wraps them.
        """
        return (
            self.cuda_graph
            and value.is_cuda
            and not (value.requires_grad or density.requires_grad)
            and not transform_active()
        )

    def _capture(
        self,
        scheme: "_Scheme",
        iteration: _Iteration,
        state: _State,
        status: ConvergenceStatus,
    ) -> torch.cuda.CUDAGraph:
        """Capture one block of iterations that updates its state in place.

        The state of the iteration and the three fields of the status are
        each the output of an eager iteration, so no two of them share
        memory and those iterations warmed up every kernel of the block.
        Each captured iteration writes the next state into the state before
        the residual, so that the old pair is not alive next to the new
        one, and then the next status. The capture runs no work, so the
        state is unchanged on return, and every replay advances it by one
        block. A checkpoint follows every replay and waits for it, so the
        graph and its memory pool are released after their last use.
        """
        fields = ("converged", "num_iterations", "residual")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(self.check_interval):
                next_state = iteration(*state, status)
                for tensor, next_tensor in zip(state, next_state, strict=True):
                    tensor.copy_(next_tensor)
                del next_state, next_tensor
                updated = status.update(scheme.residual(*state[:2]), tol=self.tol)
                for name in fields:
                    getattr(status, name).copy_(getattr(updated, name))
                del updated
        return graph


@dataclass(frozen=True)
class _Scheme:
    """Tensors and grids of one solve, in the working dtype.

    Trajectories have shape `(*batch, 1, Nt + 1, Nx)`. Routines that work on
    one time point take `(*batch, 1, Nx)`, so a computation over all time
    points at once moves the time dimension in front, where the per-node
    coefficients broadcast against it.
    """

    problem: FiniteHorizonProblem
    initial: torch.Tensor
    terminal: torch.Tensor
    demand: torch.Tensor
    diffusion: torch.Tensor
    running_cost: torch.Tensor
    newton_iterations: int

    @classmethod
    def of(cls, problem: FiniteHorizonProblem, *, newton_iterations: int) -> "_Scheme":
        """Cast the data of `problem` to its working dtype."""
        work = working_dtype(problem.initial_density)
        shape = (*problem.batch_shape, 1, problem.grid.size)
        volatility = problem.volatility.to(work)
        return cls(
            problem=problem,
            initial=problem.initial_density.to(work).expand(shape),
            terminal=problem.terminal_cost.to(work).expand(shape),
            demand=problem.demand.to(work),
            diffusion=0.5 * volatility * volatility,
            running_cost=problem.hamiltonian.running_cost(problem.grid).to(work),
            newton_iterations=newton_iterations,
        )

    @property
    def trajectory_shape(self) -> tuple[int, ...]:
        """Shape `(*batch, 1, Nt + 1, Nx)` of a trajectory."""
        *batch, nodes, size = self.initial.shape
        return (*batch, nodes, self.problem.time_grid.size, size)

    @staticmethod
    def time_first(trajectory: torch.Tensor) -> torch.Tensor:
        """View a trajectory with the time dimension in front."""
        return trajectory.movedim(-2, 0)

    @staticmethod
    def time_last(trajectory: torch.Tensor) -> torch.Tensor:
        """Undo `time_first`."""
        return trajectory.movedim(0, -2)

    def cost(self, density: torch.Tensor) -> torch.Tensor:
        r"""Return $\bar\ell + f(m^{n+1})$ for $n = 0, \dots, N_t - 1$, time first.

        Without a coupling cost the running cost serves every time step,
        with a time dimension of size one.
        """
        coupling = self.problem.coupling_cost
        if coupling is None:
            return self.running_cost.unsqueeze(0)
        later = self.time_first(density)[1:]
        coupled: torch.Tensor = coupling(later, grid=self.problem.grid)
        return self.running_cost + coupled

    def hjb_sweep(self, cost: torch.Tensor) -> torch.Tensor:
        """Return the value function from the terminal cost, backward in time."""
        steps = self.problem.time_grid.steps
        values = [self.terminal]
        for index in range(steps - 1, -1, -1):
            # Without a coupling cost, `cost` has one time point for all steps.
            values.append(
                hjb_step(
                    values[-1],
                    cost[min(index, cost.shape[0] - 1)],
                    hamiltonian=self.problem.hamiltonian,
                    demand=self.demand,
                    diffusion=self.diffusion,
                    step_size=self.problem.time_grid.step_size,
                    spacing=self.problem.grid.spacing,
                    newton_iterations=self.newton_iterations,
                )
            )
        return torch.stack(values[::-1], dim=-2)

    def fokker_planck_sweep(self, value: torch.Tensor) -> torch.Tensor:
        """Return the density from the initial density, forward in time."""
        densities = [self.initial]
        for index in range(self.problem.time_grid.steps):
            densities.append(
                fokker_planck_step(
                    densities[-1],
                    value[..., index, :],
                    hamiltonian=self.problem.hamiltonian,
                    demand=self.demand,
                    diffusion=self.diffusion,
                    step_size=self.problem.time_grid.step_size,
                    spacing=self.problem.grid.spacing,
                )
            )
        return torch.stack(densities, dim=-2)

    def iterate(
        self,
        value: torch.Tensor,
        density: torch.Tensor,
        status: ConvergenceStatus,
        *,
        relaxation: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the next pair, with converged scenarios kept as they are.

        The response and the damped density are freed on return, before the
        residual is computed.
        """
        update = torch.lerp(density, self.fokker_planck_sweep(value), relaxation)
        return (
            status.freeze(value, self.hjb_sweep(self.cost(update))),
            status.freeze(density, update),
        )

    def gap(self, value: torch.Tensor, density: torch.Tensor) -> torch.Tensor:
        r"""Return $\Phi(m) - m$, with `value` the HJB solution for `density`."""
        return self.fokker_planck_sweep(value) - density

    def iterate_with_aitken(
        self,
        value: torch.Tensor,
        density: torch.Tensor,
        gap: torch.Tensor,
        relaxation: torch.Tensor,
        status: ConvergenceStatus,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the next pair, its gap and the relaxation of the next update.

        The density moves along `gap` by the relaxation of each scenario,
        shape `(*batch,)`, and Aitken's rule gives the next relaxation from
        the gaps before and after. Converged scenarios keep their pair.
        """
        update = torch.addcmul(density, relaxation[..., None, None, None], gap)
        next_value = self.hjb_sweep(self.cost(update))
        next_gap = self.gap(next_value, update)
        return (
            status.freeze(value, next_value),
            status.freeze(density, update),
            next_gap,
            _aitken_relaxation(gap, next_gap, relaxation),
        )

    def residual(self, value: torch.Tensor, density: torch.Tensor) -> torch.Tensor:
        """Return the residual of the discrete system per scenario.

        The largest absolute value of the HJB and FP equations over the
        nodes, the time steps and the grid, both divided by the time step.
        Each equation is reduced in its own method, so that the temporaries
        of one, each the size of a trajectory, are freed before the other
        starts.
        """
        hjb, generator = self._hjb_residual_and_generator(value, density)
        return torch.maximum(hjb, self._fokker_planck_residual(density, *generator))

    def _hjb_residual_and_generator(
        self, value: torch.Tensor, density: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Return the HJB residual per scenario and the upwind generator at `value`."""
        spacing = self.problem.grid.spacing
        diffusion = self.diffusion.unsqueeze(-1)
        cost = self.cost(density)
        values = self.time_first(value)
        forward, backward = one_sided_differences(values[:-1], spacing=spacing)
        numerical, upward, downward = (
            self.problem.hamiltonian.numerical_hamiltonian_and_drifts(
                forward, backward, self.demand
            )
        )
        # Reduced at once, so that the equation is freed before the generator.
        residual = (
            (
                (values[:-1] - values[1:]) / self.problem.time_grid.step_size
                - diffusion * (forward - backward) / spacing
                + numerical
                - cost
            )
            .abs()
            .amax(dim=_REDUCED_DIMS)
        )
        generator = upwind_generator(upward, downward, diffusion, spacing=spacing)
        return residual, generator

    def _fokker_planck_residual(
        self,
        density: torch.Tensor,
        lower: torch.Tensor,
        diagonal: torch.Tensor,
        upper: torch.Tensor,
    ) -> torch.Tensor:
        """Return the FP residual per scenario for the given upwind generator."""
        densities = self.time_first(density)
        later = densities[1:]
        equation = (
            later - densities[:-1]
        ) / self.problem.time_grid.step_size - transposed_product(
            lower, diagonal, upper, later
        )
        return equation.abs().amax(dim=_REDUCED_DIMS)

    def order_rate(self, value: torch.Tensor) -> torch.Tensor:
        """Return the optimal order rate at the central difference of `value`."""
        forward, backward = one_sided_differences(
            self.time_first(value), spacing=self.problem.grid.spacing
        )
        rate = self.problem.hamiltonian.order_rate(0.5 * (forward + backward))
        return self.time_last(rate)


class _ProblemAdapter(nn.Module):
    """Module that applies a function to the problem it holds.

    `torch.func.functional_call` swaps the tensors of a module for the
    duration of its `forward` and restores them after. The problem has no
    `forward`, so this adapter gives it one that runs a solve.
    """

    def __init__(self, problem: FiniteHorizonProblem) -> None:
        """Hold `problem` as a submodule."""
        super().__init__()
        self.problem = problem

    def forward(
        self, function: Callable[[FiniteHorizonProblem], FiniteHorizonResult]
    ) -> FiniteHorizonResult:
        """Return `function(problem)`."""
        return function(self.problem)


def _concatenate(
    statuses: list[ConvergenceStatus], name: str, batch_shape: torch.Size
) -> torch.Tensor:
    """Concatenate one field of the statuses of the chunks into the batch shape."""
    return torch.cat([getattr(status, name) for status in statuses]).reshape(
        batch_shape
    )


def _aitken_relaxation(
    previous: torch.Tensor, gap: torch.Tensor, relaxation: torch.Tensor
) -> torch.Tensor:
    r"""Return the relaxation of Aitken's rule per scenario.

    $-\omega \langle r, r' - r \rangle / \lVert r' - r \rVert^2$ for the gaps $r$
    before and $r'$ after a step of relaxation $\omega$, kept in
    $[10^{-2}, 1]$. Where the gap did not change the relaxation is kept. The
    bounds are applied through masks, so the derivative is that of the
    branch taken.

    Args:
        previous: Gap before the step, shape `(*batch, V, Nt + 1, Nx)`.
        gap: Gap after the step, of the same shape.
        relaxation: Relaxation of the step, shape `(*batch,)`.

    Returns:
        The relaxation of the next step, shape `(*batch,)`.
    """
    change = gap - previous
    projection = (previous * change).sum(dim=_SCENARIO_DIMS)
    squared_norm = change.square().sum(dim=_SCENARIO_DIMS)
    moved = squared_norm > 0.0
    estimate = -relaxation * projection / torch.where(moved, squared_norm, 1.0)
    estimate = torch.where(moved, estimate, relaxation)
    return torch.where(
        estimate > 1.0,
        1.0,
        torch.where(estimate >= _MIN_RELAXATION, estimate, _MIN_RELAXATION),
    )
