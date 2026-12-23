r"""Newton's method for the finite-horizon mean field game.

`NewtonSolver` solves the discrete system of
`meanflux.core.FiniteHorizonProblem` that `meanflux.FixedPointSolver`
solves, the scheme of Achdou and Capuzzo-Dolcetta (2010), by Newton's
method on all time steps at once (Achdou and Laurière, 2020). The
Fokker-Planck (FP) equations of the scheme are linear in the density. For a
value function $u$ they have one solution $m = M(u)$, the forward sweep of
`meanflux.numerics.fokker_planck_step` under the drifts of $u$, which is
nonnegative and of mass one. The solver eliminates the density this way,
as `meanflux.ErgodicSolver` does in the stationary system, and applies
Newton's method to the HJB equations

$$
R^n(u) = \frac{u^n - u^{n+1}}{\Delta t} - \nu \, \Delta_h u^n
+ g\big(D^+ u^n, D^- u^n\big) - \bar\ell - f\big(M(u)^{n+1}\big) = 0 ,
\qquad n = 0, \dots, N_t - 1 ,
$$

in the unknowns $u^0, \dots, u^{N_t - 1}$, with $u^{N_t}$ the terminal
cost. Every iterate then has a nonnegative density of mass one and
satisfies the FP equations to rounding, which Newton's method on the pair
$(u, m)$ does not ensure.

The derivatives of the numerical Hamiltonian $g$ are the upwind drifts, so
the HJB equations linearised for a given density are

$$
(L w)^n = \frac{w^n - w^{n+1}}{\Delta t} - A_n w^n ,
$$

with the upwind generator $A_n$ of the drifts at $u^n$. The density
answers a change $w$ of the value through the linearised FP equations,

$$
\frac{z^{n+1} - z^n}{\Delta t} = A_n^\top z^{n+1}
+ \big(\partial_u A_n [w^n]\big)^\top m^{n+1} , \qquad z^0 = 0 ,
$$

whose solution is $z = M'(u) \, w$, and the Jacobian of the equations is
$R'(u) = L - F \, M'(u)$ with $F$ the derivative of the coupling cost in
the density. Both $L$ and the FP operator are block bidiagonal in time, so
$L^{-1}$ is a backward sweep and $M'(u)$ a forward sweep of tridiagonal
solves, with the matrices $I - \Delta t \, A_n$ and their transposes. These
matrices belong to the linearisation, so the solver factors them once per
Newton iteration, and every sweep of that iteration is a substitution with
the same factors, for the matrix and for its transpose. The Jacobian itself
is dense in space and time when the game is coupled, and it is never formed.
A Newton step $\delta u = L^{-1} y$ solves

$$
\big(I - F \, M'(u) \, L^{-1}\big) \, y = -R(u) ,
$$

the Newton system preconditioned on the right by the control problem
without coupling (Saad, 2003, Section 9.3.2). The solver applies a fixed
number of GMRES iterations to it (Saad and Schultz, 1986), each of which
costs one backward and one forward sweep, with no host read. Without a
coupling cost the matrix is the identity, and the step is the exact Newton
step of the control problem. The derivative $\partial_u A_n$ comes from
one forward-mode product through the drifts per Newton iteration, since
each drift of the Engquist-Osher Hamiltonian depends on one difference
only, and $F$ from one forward-mode product through the coupling cost per
GMRES iteration. Both hold for every Hamiltonian and coupling cost, with
the derivatives that their masks fix at a kink.

With the preconditioner on the right, GMRES minimises the residual
$\rho = R(u) + R'(u) \, \delta u$ of the Newton system itself, and the
slope of the merit function $\phi = \tfrac{1}{2} \lVert R \rVert^2$ along
the step is $-(\lVert R \rVert^2 - \lVert \rho \rVert^2)$, negative as soon
as GMRES lowers the residual (Brown and Saad, 1990). The step length is
the largest of $1, 1/2, \dots, 2^{-5}$ that satisfies
$\phi(u + t \, \delta u) \le (1 - 2 c \, t) \, \phi(u)$ with $c = 10^{-4}$,
the Armijo condition of the exact Newton direction, which an inexact one
can meet when $\lVert \rho \rVert^2 \le (1 - c) \lVert R \rVert^2$. One FP
sweep gives the densities of all step lengths, and when none is accepted
the one with the smallest merit is taken. With inexact steps
the iteration converges linearly near the solution, at a rate set by the
reduction that GMRES reaches, and quadratically when GMRES solves the
Newton system (Dembo, Eisenstat and Steihaug, 1982).

The iteration starts from the first iterate of `FixedPointSolver`, the HJB
solution for the `density_guess` of the problem, and without one for the
initial density held at every time. A game without a coupling cost is
solved by this start. The solver stops on the largest absolute value of the
HJB equations, in units per time, and tracks convergence with
`meanflux.core.ConvergenceStatus`. The nodes of a problem are
independent games, like its scenarios. Each node of each scenario has
its own Krylov space, step length and convergence flag, so `V` nodes solved
together return what each returns alone, and the status of a scenario
reports the largest residual and iteration count of its nodes. A problem
with a `meanflux.SupplyNetwork` is rejected.

One iteration with $k$ GMRES iterations costs one factorisation of the
matrices of every time step, $2k + 1$ sweeps of substitutions on the batch
and one FP sweep on six copies of it, where an iteration of
`FixedPointSolver` costs one FP sweep and one HJB sweep of several Newton
iterations per step. A substitution takes between a quarter and a half
of the tensor operations of a tridiagonal solve, and an iteration about
half of those it took with a solve in every sweep.

A solve of $B$ scenarios holds at its peak about $2k + 2\ell + 12$
trajectories of shape `(B, V, Nt + 1, Nx)`. The Krylov basis of $k + 1$
vectors is copied once while a vector is added, and the factors are
$2\ell + 3$ trajectories, with $\ell$ the number of reduction levels of
the tridiagonal solver. A batch that fills the device has $\ell = 0$, 32
trajectories with the default of ten GMRES iterations, and a small batch up
to $\lceil \log_2 N_x \rceil$ levels. The line search holds the values and
the densities of its six step lengths, about 25 trajectories with the
temporaries of one evaluation of the equations. With `chunk_size` $c$ the
solver flattens the batch and solves $c$ scenarios at a time, as
`FixedPointSolver` does, writing each chunk into the three output
trajectories. The peak then falls to the three outputs of the batch and the
peak of one chunk, and each chunk stops on its own flags.

On a GPU a small solve is bound by kernel launches, several thousand per
iteration. Between two host reads of the flags an iteration has no Python
branch on tensor values, so with `cuda_graph` the solver captures one block
of `check_interval` iterations as a CUDA graph and replays it, one launch
per block, as `FixedPointSolver` does. The graph reads and writes the
value, the density, the equations and the status in place, and its private
memory pool holds the temporaries of one block until the solve returns.
`torch.cuda.graph` synchronises the device once per capture, and with
`chunk_size` every chunk captures its own graph. Under capture the
tridiagonal factorisation picks its own number of reduction levels, so the
result differs from the eager one by rounding only.

References:
    Y. Achdou and I. Capuzzo-Dolcetta (2010). Mean field games: numerical
    methods. *SIAM Journal on Numerical Analysis*, 48(3), 1136-1162.

    Y. Achdou and M. Laurière (2020). Mean field games and applications:
    numerical aspects. In *Mean Field Games*, Lecture Notes in Mathematics
    2281, 249-307. Springer.

    P. N. Brown and Y. Saad (1990). Hybrid Krylov methods for nonlinear
    systems of equations. *SIAM Journal on Scientific and Statistical
    Computing*, 11(3), 450-481.

    R. S. Dembo, S. C. Eisenstat and T. Steihaug (1982). Inexact Newton
    methods. *SIAM Journal on Numerical Analysis*, 19(2), 400-408.

    Y. Saad (2003). *Iterative Methods for Sparse Linear Systems*, 2nd
    edition. SIAM.

    Y. Saad and M. H. Schultz (1986). GMRES: a generalized minimal residual
    algorithm for solving nonsymmetric linear systems. *SIAM Journal on
    Scientific and Statistical Computing*, 7(3), 856-869.
"""

from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as F

from meanflux.core._cuda_graphs import capturable, capture_block
from meanflux.core._transforms import transform_active
from meanflux.core._truncation import warn_if_truncated
from meanflux.core._validation import positive_float, validate_count
from meanflux.core.convergence import ConvergenceStatus
from meanflux.core.finite_horizon import FiniteHorizonProblem, FiniteHorizonResult
from meanflux.core.solver_base import Solver
from meanflux.numerics._gmres import gmres
from meanflux.numerics._tridiagonal_factorization import (
    TridiagonalFactorization,
    factor_tridiagonal,
    solve_factored_tridiagonal,
)
from meanflux.numerics._tridiagonal_product import transposed_product
from meanflux.numerics.operators import one_sided_differences, upwind_generator
from meanflux.solvers._chunks import solve_in_chunks
from meanflux.solvers._line_search import armijo_index
from meanflux.solvers._scheme import _Scheme

__all__ = ["NewtonSolver"]

# Number of step lengths of the line search, 1 down to 2^-5. Each one costs
# an FP sweep and three trajectories of memory.
_STEP_LENGTHS = 6
# Dimensions of the equations that belong to one node: time and grid.
_NODE_DIMS = (-2, -1)

# The value, the density and the HJB equations of an iterate.
_State = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class NewtonSolver(Solver[FiniteHorizonProblem, FiniteHorizonResult]):
    r"""Newton's method on the HJB equations of a finite-horizon game.

    The algorithm of the module description. The solver holds Python
    options only. One iteration costs `2 * gmres_iterations + 1` sweeps of
    the time grid and a line search, thousands of tensor operations, so by
    default it reads the convergence flags on the host after every
    iteration, one synchronisation each.

    A game that has not converged after `max_iter` iterations is returned
    as it is, with `status.converged` false. With several nodes, a scenario
    has converged when all its nodes have, and its count and its residual
    are the largest of its nodes.

    Args:
        max_iter: Maximum number of iterations, at least 1.
        tol: Positive tolerance on the residual of the discrete system.
        check_interval: Number of iterations between two host reads of the
            convergence flags, at least 1. The result does not depend on it.
        gmres_iterations: GMRES iterations of each Newton step, at least 1.
            More of them give a step closer to the Newton step, at two
            sweeps each.
        newton_iterations: Newton iterations of each implicit HJB step of
            the start, at least 1 (see `meanflux.numerics.hjb_step`).
        chunk_size: Number of scenarios solved at a time, at least 1, or
            `None` to solve the whole batch at once. The result does not
            depend on it beyond rounding, and the convergence flags are read
            once per checkpoint of each chunk.
        cuda_graph: Whether to capture the `check_interval` iterations
            between two checkpoints once as a CUDA graph and replay it for
            every later full block. The first block runs eagerly, as the
            warm-up that PyTorch asks for before a capture, and so does a
            last block shorter than `check_interval`. The graph is used on a
            CUDA device only, and not when autograd records the solve or a
            `torch.func` transform wraps it. The solver then runs eagerly,
            so the option never changes what a solve can do. The result
            equals the eager one up to rounding (see the module
            description).
        validate: Whether to warn when the grid truncates the density, that
            is when the density at an end of the grid exceeds $10^{-3}$ of
            its largest value at a time point
            (`FiniteHorizonResult.relative_boundary_density`). The check
            reads one value on the host after the solve, whatever the number
            of chunks. It is skipped inside `torch.func` transforms, where
            no value can be read.

    Raises:
        TypeError: If an option is not a Python number or bool of the right
            kind.
        ValueError: If an option is out of range.

    Example:
        The inventory game with a congestion cost so strong that the plain
        fixed-point iteration does not converge.

        >>> import torch
        >>> from meanflux import (
        ...     FiniteHorizonProblem, Grid, LocalCouplingCost, NewtonSolver,
        ...     OrderRateHamiltonian, TimeGrid,
        ... )
        >>> grid = Grid(lower=-6.0, upper=8.0, size=57)
        >>> points = grid.points(dtype=torch.float64)
        >>> density = torch.exp(-2.0 * (points - 1.0) ** 2)
        >>> density = density / (grid.spacing * density.sum())
        >>> problem = FiniteHorizonProblem(
        ...     hamiltonian=OrderRateHamiltonian(1.0, 0.5, 4.0, dtype=torch.float64),
        ...     grid=grid,
        ...     time_grid=TimeGrid(horizon=1.0, steps=10),
        ...     demand=0.8,
        ...     volatility=0.5,
        ...     initial_density=density,
        ...     coupling_cost=LocalCouplingCost(8.0, dtype=torch.float64),
        ... )
        >>> result = NewtonSolver(tol=1e-10).solve(problem)
        >>> bool(result.status.converged)
        True
        >>> result.density.shape
        torch.Size([1, 11, 57])
    """

    def __init__(
        self,
        *,
        max_iter: int = 50,
        tol: float = 1e-8,
        check_interval: int = 1,
        gmres_iterations: int = 10,
        newton_iterations: int = 4,
        chunk_size: int | None = None,
        cuda_graph: bool = False,
        validate: bool = False,
    ) -> None:
        """Check and store the options."""
        super().__init__()
        for name, count in (
            ("max_iter", max_iter),
            ("check_interval", check_interval),
            ("gmres_iterations", gmres_iterations),
            ("newton_iterations", newton_iterations),
        ):
            validate_count(count, name, minimum=1)
        if chunk_size is not None:
            validate_count(chunk_size, "chunk_size", minimum=1)
        for name, flag in (("cuda_graph", cuda_graph), ("validate", validate)):
            if not isinstance(flag, bool):
                raise TypeError(
                    f"Expected {name} to be a bool, got {type(flag).__name__}."
                )
        self.max_iter = max_iter
        self.tol = positive_float(tol, "tol")
        self.check_interval = check_interval
        self.gmres_iterations = gmres_iterations
        self.newton_iterations = newton_iterations
        self.chunk_size = chunk_size
        self.cuda_graph = cuda_graph
        self.validate = validate

    def extra_repr(self) -> str:
        """Show the options."""
        return (
            f"max_iter={self.max_iter}, tol={self.tol}, "
            f"check_interval={self.check_interval}, "
            f"gmres_iterations={self.gmres_iterations}, "
            f"newton_iterations={self.newton_iterations}, "
            f"chunk_size={self.chunk_size}, cuda_graph={self.cuda_graph}, "
            f"validate={self.validate}"
        )

    def forward(self, problem: FiniteHorizonProblem) -> FiniteHorizonResult:
        """Solve the discrete system of `problem`.

        Args:
            problem: The finite-horizon game to solve.

        Returns:
            The value function, the density and the order rate at every time
            point, shape `(*batch, V, Nt + 1, Nx)` in the dtype of the
            problem, and the convergence status per scenario.

        Raises:
            TypeError: If `problem` is not a `FiniteHorizonProblem`.
            ValueError: If `problem` has a network, whose couplings between
                the nodes this solver does not compute.

        Warns:
            UserWarning: With `validate`, if the grid truncates the density
                of a node at a time point.
        """
        if not isinstance(problem, FiniteHorizonProblem):
            raise TypeError(
                "Expected problem to be a FiniteHorizonProblem, "
                f"got {type(problem).__name__}."
            )
        if problem.network is not None:
            raise ValueError(
                "NewtonSolver solves independent nodes, and the problem has "
                "a network. Solve it with GaussSeidelSolver(NewtonSolver())."
            )
        scenarios = problem.batch_shape.numel()
        if self.chunk_size is None or scenarios <= self.chunk_size:
            result = self._solve(problem)
        else:
            result = solve_in_chunks(self._solve, problem, self.chunk_size)
        if self.validate and not transform_active():
            warn_if_truncated(
                result.relative_boundary_density(),
                problem.grid,
                density="density at a time point",
                result="FiniteHorizonResult",
            )
        return result

    def _solve(self, problem: FiniteHorizonProblem) -> FiniteHorizonResult:
        """Solve every scenario of `problem` at once.

        The iterations run in blocks of `check_interval`, each followed by a
        checkpoint. With `cuda_graph`, the second full block is captured and
        every later full block is a replay of that graph.
        """
        scheme = _Scheme.of(problem, newton_iterations=self.newton_iterations)
        held = scheme.start_density()
        value = scheme.hjb_sweep(scheme.cost(held))
        density = scheme.fokker_planck_sweep(value)
        state = (value, density, _equations(scheme, value, density))
        del held, value, density
        status = ConvergenceStatus.start(_residual(*state), tol=self.tol)
        step = partial(
            _step,
            scheme,
            scheme.stacked(_STEP_LENGTHS),
            gmres_iterations=self.gmres_iterations,
        )
        graph: torch.cuda.CUDAGraph | None = None
        for start in range(0, self.max_iter, self.check_interval):
            count = min(self.check_interval, self.max_iter - start)
            full = count == self.check_interval
            if (
                graph is None
                and full
                and start > 0
                and self.cuda_graph
                and capturable(*state)
            ):
                graph = capture_block(
                    step,
                    _residual,
                    state,
                    status,
                    count=self.check_interval,
                    tol=self.tol,
                )
            if graph is not None and full:
                graph.replay()
            else:
                for _ in range(count):
                    state = step(*state, status)
                    status = status.update(_residual(*state), tol=self.tol)
            if status.should_stop(
                start + count - 1, check_interval=self.check_interval
            ):
                break
        value, density, _ = state
        dtype = problem.initial_density.dtype
        return FiniteHorizonResult(
            value=value.to(dtype),
            density=density.to(dtype),
            order_rate=scheme.order_rate(value).to(dtype),
            status=ConvergenceStatus(
                converged=status.converged.all(dim=-1),
                num_iterations=status.num_iterations.amax(dim=-1),
                residual=status.residual.amax(dim=-1),
            ),
        )


@dataclass(frozen=True)
class _Linearisation:
    r"""The discrete system linearised at a value function and its density.

    Attributes:
        scheme: The discrete system.
        density: The density $M(u)$, shape `(*batch, V, Nt + 1, Nx)`.
        implicit: The matrices $I - \Delta t \, A_n$ of the time steps with
            their factors, one entry per step, each for systems of shape
            `(*batch, V, Nx)`. The backward sweeps solve with them and the
            forward sweeps with their transposes.
        slopes: Derivatives of the upward drift in the forward difference
            and of the downward drift in the backward difference, each of
            shape `(*batch, V, Nt, Nx)`.
    """

    scheme: _Scheme
    density: torch.Tensor
    implicit: tuple[TridiagonalFactorization, ...]
    slopes: tuple[torch.Tensor, torch.Tensor]

    @classmethod
    def at(
        cls, scheme: _Scheme, value: torch.Tensor, density: torch.Tensor
    ) -> "_Linearisation":
        """Linearise the system at `value`, whose density is `density`."""
        problem = scheme.problem
        spacing, steps = problem.grid.spacing, problem.time_grid.steps
        step_size = problem.time_grid.step_size
        demand, fill_factor = scheme.demand[:steps], scheme.fill_factor[:steps]
        differences = one_sided_differences(
            scheme.time_first(value)[:-1], spacing=spacing
        )

        def drifts(
            forward: torch.Tensor, backward: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return problem.hamiltonian.upwind_drifts(
                forward, backward, demand, fill_factor
            )

        # Each drift reads one difference, so unit tangents in both give
        # the derivative of each drift in its own difference.
        linearised = torch.func.jvp(
            drifts,
            differences,
            (torch.ones_like(differences[0]), torch.ones_like(differences[1])),
        )
        (upward, downward), slopes = linearised[0], linearised[1]
        lower, diagonal, upper = upwind_generator(
            upward, downward, scheme.diffusion.unsqueeze(-1), spacing=spacing
        )
        implicit = (
            torch.mul(lower, -step_size),
            torch.mul(diagonal, -step_size).add_(1.0),
            torch.mul(upper, -step_size),
        )
        # One factorisation per time step, since a sweep solves one step at
        # a time and the number of reduction levels follows the systems of
        # one solve.
        return cls(
            scheme=scheme,
            density=density,
            implicit=tuple(
                factor_tridiagonal(*(band[index] for band in implicit))
                for index in range(steps)
            ),
            slopes=(scheme.time_last(slopes[0]), scheme.time_last(slopes[1])),
        )

    def value_response(self, source: torch.Tensor) -> torch.Tensor:
        r"""Return $L^{-1} c$, the value of the linearised HJB steps for a source.

        A backward sweep of $(I - \Delta t \, A_n) w^n = w^{n+1} + \Delta t \,
        c^n$ from $w^{N_t} = 0$.

        Args:
            source: Source $c$ of every time step, shape `(*batch, V, Nt, Nx)`.

        Returns:
            $w^0, \dots, w^{N_t - 1}$, of the same shape.
        """
        step_size = self.scheme.problem.time_grid.step_size
        response = torch.zeros_like(source[..., 0, :])
        responses = []
        for index in range(source.shape[-2] - 1, -1, -1):
            response = solve_factored_tridiagonal(
                self.implicit[index],
                torch.add(response, source[..., index, :], alpha=step_size),
            )
            responses.append(response)
        return torch.stack(responses[::-1], dim=-2)

    def density_response(self, direction: torch.Tensor) -> torch.Tensor:
        r"""Return $M'(u) \, w$, the change of the density with the value.

        The change of the generators with $w$ acts on the density as a
        source, and a forward sweep of $(I - \Delta t \, A_n^\top) z^{n+1} =
        z^n + \Delta t \, (\partial_u A_n [w^n])^\top m^{n+1}$ from
        $z^0 = 0$ gives the change of the density.

        Args:
            direction: Change $w$ of the value at every time step, shape
                `(*batch, V, Nt, Nx)`.

        Returns:
            $z^0, \dots, z^{N_t}$, shape `(*batch, V, Nt + 1, Nx)`.
        """
        problem = self.scheme.problem
        step_size = problem.time_grid.step_size
        forward, backward = one_sided_differences(
            direction, spacing=problem.grid.spacing
        )
        # The generator is linear in the drifts, so its change is the
        # generator of their changes, without diffusion.
        change = upwind_generator(
            self.slopes[0] * forward,
            self.slopes[1] * backward,
            direction.new_zeros(1),
            spacing=problem.grid.spacing,
        )
        source = transposed_product(*change, self.density[..., 1:, :])
        response = torch.zeros_like(source[..., 0, :])
        responses = [response]
        for index in range(source.shape[-2]):
            response = solve_factored_tridiagonal(
                self.implicit[index],
                torch.add(response, source[..., index, :], alpha=step_size),
                adjoint=True,
            )
            responses.append(response)
        return torch.stack(responses, dim=-2)

    def preconditioned_product(self, source: torch.Tensor) -> torch.Tensor:
        r"""Return $(I - F \, M'(u) \, L^{-1}) \, y$ for the Krylov iteration.

        Args:
            source: $y$, with the time steps and the grid of every node
                flattened, shape `(*batch, V, Nt * Nx)`.

        Returns:
            The product, of the same shape.
        """
        scheme = self.scheme
        if scheme.problem.coupling_cost is None:
            return source
        direction = self.value_response(source.unflatten(-1, self.slopes[0].shape[-2:]))
        coupled: torch.Tensor = torch.func.jvp(
            scheme.cost, (self.density,), (self.density_response(direction),)
        )[1]
        return source - scheme.time_last(coupled).flatten(-2)


def _equations(
    scheme: _Scheme, value: torch.Tensor, density: torch.Tensor
) -> torch.Tensor:
    """Return the HJB equations of every time step, shape `(*batch, V, Nt, Nx)`."""
    return scheme.time_last(scheme.hjb_equations(value, density)[0])


def _size(equations: torch.Tensor) -> torch.Tensor:
    """Return the largest absolute equation per node and scenario."""
    return equations.abs().amax(dim=_NODE_DIMS)


def _residual(
    value: torch.Tensor, density: torch.Tensor, equations: torch.Tensor
) -> torch.Tensor:
    """Return the residual of the state of an iteration, the size of its equations.

    The density of an iterate solves the FP equations, so the HJB equations
    are all that is left of the discrete system.
    """
    return _size(equations)


def _merit(equations: torch.Tensor) -> torch.Tensor:
    """Return half the sum of the squared equations per node and scenario."""
    return 0.5 * equations.square().sum(dim=_NODE_DIMS)


def _step(
    scheme: _Scheme,
    search: _Scheme,
    value: torch.Tensor,
    density: torch.Tensor,
    equations: torch.Tensor,
    status: ConvergenceStatus,
    *,
    gmres_iterations: int,
) -> _State:
    """Take one Newton step of the games that have not converged.

    Args:
        scheme: The discrete system.
        search: The same system with one copy of every scenario per step
            length, for the line search.
        value: Value function of the iterate, shape
            `(*batch, V, Nt + 1, Nx)`.
        density: Its density, of the same shape.
        equations: Its HJB equations, shape `(*batch, V, Nt, Nx)`.
        status: Status per node and scenario.
        gmres_iterations: GMRES iterations of the Newton system.

    Returns:
        The next value, its density and its HJB equations.
    """
    linearisation = _Linearisation.at(scheme, value, density)
    source = gmres(
        linearisation.preconditioned_product,
        -equations.flatten(-2),
        iterations=gmres_iterations,
    )
    # The terminal cost is given, so the last time point does not move.
    direction = F.pad(
        linearisation.value_response(source.unflatten(-1, equations.shape[-2:])),
        (0, 0, 0, 1),
    )
    # Freed before the line search, which holds the most memory.
    del linearisation, source
    step = _line_search(scheme, search, value, direction, _merit(equations))
    del direction
    return (
        status.freeze(value, step[0]),
        status.freeze(density, step[1]),
        status.freeze(equations, _equations(scheme, *step)),
    )


def _line_search(
    scheme: _Scheme,
    search: _Scheme,
    value: torch.Tensor,
    direction: torch.Tensor,
    merit: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the step along `direction` that the line search takes.

    Every step length is tried, along a new leading dimension, with one FP
    sweep for all of them, and the choice per node and scenario is gathered
    from them. The lengths are made on the device, since copying them from
    the host would synchronise.

    Args:
        scheme: The discrete system.
        search: The system with one copy of every scenario per step length.
        value: Value function of the iterate, shape `(*batch, V, Nt + 1, Nx)`.
        direction: Newton direction, of the same shape.
        merit: Merit of the iterate, shape `(*batch, V)`.

    Returns:
        The value of the chosen step and its density.
    """
    powers = torch.arange(_STEP_LENGTHS, dtype=value.dtype, device=value.device)
    lengths = powers.neg().exp2().reshape(-1, *(1,) * value.dim())
    values = value + lengths * direction
    densities = search.fokker_planck_sweep(values)
    # One step length at a time: the equations of one hold about ten
    # trajectories while they are evaluated, and the merit is all they give.
    merits = torch.stack(
        [
            _merit(_equations(scheme, values[index], densities[index]))
            for index in range(_STEP_LENGTHS)
        ]
    )
    chosen = armijo_index(merit, merits, lengths)
    index = chosen.reshape(1, *chosen.shape, 1, 1).expand(1, *value.shape)
    return values.gather(0, index).squeeze(0), densities.gather(0, index).squeeze(0)
