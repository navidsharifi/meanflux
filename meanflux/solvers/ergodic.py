r"""Newton's method and policy iteration for the ergodic mean field game.

The discrete ergodic system of `meanflux.core.ErgodicProblem` is the
stationary form of the scheme of Achdou and Capuzzo-Dolcetta (2010) that
`meanflux.FixedPointSolver` solves over a finite horizon. On a grid of
$N_x$ points it reads

$$
\begin{aligned}
\lambda - \nu \, (\Delta_h u)_i + g\big((D^+ u)_i, (D^- u)_i\big)
&= \bar\ell_i + f_i(m) , \\
(A_u^\top m)_i + \mu &= 0 , \qquad
h \sum_i m_i = 1 , \qquad h \sum_i u_i = 0 ,
\end{aligned}
$$

with the upwind generator $A_u$ of the optimal drifts at $u$, so that the
Fokker-Planck (FP) equation is the adjoint of the linearised HJB equation,
as in the finite-horizon scheme. The numerical Hamiltonian $g$ reads the
demand and the fill factor of the node.

$A_u$ is tridiagonal, the generator of a birth-death chain on the grid,
with the rate $a_i$ from point $i$ up to $i + 1$ and $b_i$ down to $i - 1$.
Row $i$ of $A_u^\top m = 0$ states that the net flux
$J_i = a_i m_i - b_{i+1} m_{i+1}$ across the face between $i$ and $i + 1$
does not change, $J_{i-1} = J_i$, and the reflecting end gives
$J_{-1} = 0$. Every flux then vanishes, which is detailed balance (Norris,
1997, Chapter 3), and the stationary density is the normalised product

$$
m_i \propto \prod_{j < i} \frac{a_j}{b_{j+1}} ,
$$

positive whenever $\nu > 0$, since then every rate is at least
$\nu / h^2$. `ErgodicSolver` eliminates the density this way, as the
cumulative sum of $\log a_j - \log b_{j+1}$, and applies Newton's method to
the $N_x + 1$ HJB equations and the normalisation in $z = (u, \lambda)$,
with $m = m(u)$. Every iterate then has a positive density of mass one, and
the FP equations hold to rounding. The Jacobian comes from forward-mode
differentiation of the equations, one Jacobian-vector product per unknown,
so it holds for every Hamiltonian and coupling cost, kinks included, with
the derivatives that the masks of the Hamiltonian fix, and it carries the
dependence of the coupling cost on $u$ through $m(u)$. Each step solves the
dense system with `torch.linalg.solve_ex`, batched over the scenarios and
without a host read. The step length is the largest of
$1, 1/2, \dots, 2^{-9}$ that satisfies the Armijo condition on the merit
function $\phi(z) = \tfrac{1}{2} \lVert R(z) \rVert^2$ of the residual $R$,
evaluated for all of them at once (Nocedal and Wright, 2006, Section 11.2).
When none does, the step with the smallest merit is taken, even if it
raises $\phi$. At a kink of the Hamiltonian the Newton direction need not
be a direction of descent, and a step that never moves would stall there.

Newton's method on the coupled equations needs a start close to the
solution. From a density $m_0$ the solver first solves the HJB equation
with the coupling cost frozen at $m_0$, again by Newton's method on
$(u, \lambda)$, which is Howard's policy iteration (Bokanowski, Maroso
and Zidani, 2009), and starts the coupled iteration from its solution. A
game without a coupling cost is then already solved. The density $m_0$ is
the `density_guess` of the problem, and the uniform density without one.
From the stationary density of a nearby game the coupled iteration starts
next to its solution. When a game has several equilibria, a guess close
enough to one of them leads to that one. The solver stops on the largest
absolute value of the equations of each stage and freezes converged games
with `meanflux.core.ConvergenceStatus`, so a batched solve returns what
each scenario returns alone.

The nodes of a problem are independent games, like its scenarios. Each
node of each scenario has its own step length, convergence flag and stage,
so `V` nodes solved together return what each returns alone, and the
status of a scenario reports the largest residual and iteration count of
its nodes. The couplings between the nodes of a network are not computed
here.

For a given density $m$ the Jacobian of the HJB equations and the
normalisation needs no differentiation. It is the bordered matrix

$$
\partial_z R(z; m) =
\begin{pmatrix} -A_u & 1 \\ h \, 1^\top & 0 \end{pmatrix} ,
$$

since the derivatives of the numerical Hamiltonian are the upwind drifts.
The rows of $A_u$ sum to zero, so a step $\delta u$ is fixed up to a
constant, and it is found with $\delta u_k = 0$ at one point $k$. Without
row and column $k$ the matrix $-A_u$ is nonsingular and tridiagonal, and
two solves with `meanflux.numerics.solve_tridiagonal`, for the equations
and for the vector of ones, give $\delta u$ as a function of
$\delta \lambda$. Equation $k$ then gives $\delta \lambda$, and the
normalisation gives the constant. The inverse of the reduced matrix holds
the expected times before the controlled chain first reaches point $k$
(Norris, 1997, Section 3.3), which grow exponentially with the distance
when the drift points away from $k$. The point is therefore the mode of
the stationary density of the policy. The HJB stage of the start and the
policy iteration below take their steps this way, at a cost linear in
$N_x$ and without a matrix.

The Jacobian of the coupled equations has $(N_x + 1)^2$ entries per node
and scenario, since the coupling cost of a point depends on the value at
every point through $m(u)$. Building it holds about 15 such matrices at
its peak, which for 201 grid points is about 5 MB per node and scenario in
float64. The dense solve costs $O(N_x^3)$ operations for each of them per
iteration, which suits grids of a few hundred points. Gradients flow
through every step of the unrolled iteration.

On a GPU a solve on a few hundred points is bound by kernel launches.
Between two host reads of the flags an iteration of any stage has no Python
branch on tensor values, the dense solve and the line search included, so
with `cuda_graph` the solver captures one block of `check_interval`
iterations of each stage as a CUDA graph and replays it, one launch per
block, as `meanflux.FixedPointSolver` does. The graph reads and writes the
unknowns, their equations and the status in place. A capture costs about as
much host time as the eager block it stands for, so a stage gains from its
third block on. Under capture the tridiagonal solver picks its own number of
reduction levels, so the result differs from the eager one by rounding only.

Newton's method converges from this start on the monotone couplings of the
test suite. A herding coupling is not monotone, and there the merit
function can have a local minimum at a kink of the numerical Hamiltonian,
short of the equilibrium, where no step along the Newton direction lowers
it. A scenario that Newton's method leaves unsolved is therefore solved
again from the same start by the policy iteration of Cacace, Camilli and
Goffi (2021). With the policy and the stationary density $m^k = m(u^k)$ of
the iterate, it solves the HJB equation linearised at $u^k$ with the
coupling cost frozen at $m^k$,

$$
z^{k+1} = z^k - \big(\partial_z R(z^k; m^k)\big)^{-1} R(z^k; m^k) ,
$$

where $R(z; m)$ denotes the HJB equations and the normalisation for a
given density. This is the Newton step without the derivative of the
coupling cost through $m(u)$. It takes the full step and uses no merit
function, so a kink does not stop it, and it converges at a linear rate.
It solves every herding game of the test suite that stops Newton's
method. On a strongly monotone coupling it can diverge, which is why
Newton's method runs first. A scenario that neither method solves is
returned from Newton's method.

At a local minimum of the merit function Newton's method cycles. A line
search without an acceptable step length raises the merit, the next steps
lower it to the same minimum, and the search fails again. A scenario is
therefore handed over to the policy iteration after five failed line
searches, before Newton's method has used its budget. Failed searches do
not prove a stall. On strongly monotone couplings Newton's method also
recovers after several of them, and the policy iteration can diverge there.
A scenario that the policy iteration leaves unsolved therefore goes back to
Newton's method, which resumes at the iterate it had reached and takes the
steps of an uninterrupted run. The handover saves iterations, and it loses
no scenario that Newton's method solves.

References:
    Y. Achdou and I. Capuzzo-Dolcetta (2010). Mean field games: numerical
    methods. *SIAM Journal on Numerical Analysis*, 48(3), 1136-1162.

    O. Bokanowski, S. Maroso and H. Zidani (2009). Some convergence results
    for Howard's algorithm. *SIAM Journal on Numerical Analysis*, 47(4),
    3001-3026.

    S. Cacace, F. Camilli and A. Goffi (2021). A policy iteration method for
    mean field games. *ESAIM: Control, Optimisation and Calculus of
    Variations*, 27, 85.

    J. R. Norris (1997). *Markov Chains*. Cambridge University Press.

    J. Nocedal and S. J. Wright (2006). *Numerical Optimization*, 2nd
    edition. Springer.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Literal

import torch
import torch.nn.functional as F

from meanflux.core._transforms import transform_active, vmap_active
from meanflux.core._truncation import warn_if_truncated
from meanflux.core._validation import positive_float, validate_count
from meanflux.core.convergence import ConvergenceStatus
from meanflux.core.ergodic import ErgodicProblem, ErgodicResult
from meanflux.core.precision import working_dtype
from meanflux.core.solver_base import Solver
from meanflux.numerics.operators import one_sided_differences, upwind_generator
from meanflux.numerics.tridiagonal import solve_tridiagonal
from meanflux.solvers._blocks import iterate_in_blocks
from meanflux.solvers._line_search import armijo_index

__all__ = ["ErgodicSolver"]

# Number of step lengths of the line search, 1 down to 2^-9.
_STEP_LENGTHS = 10

# Failed line searches after which a game is handed over to policy iteration.
# A smaller number hands over more games that only Newton's method solves, and
# a larger one spends more iterations on games that it does not solve.
_FAILED_SEARCHES = 5

_Residual = Callable[[torch.Tensor], torch.Tensor]
# The unknowns and their equations, followed in the coupled stage by two
# counts per game, of the failed line searches and of the iterations before
# the handover.
_State = tuple[torch.Tensor, ...]


class ErgodicSolver(Solver[ErgodicProblem, ErgodicResult]):
    r"""Newton's method on the value, the stationary density and the ergodic constant.

    The algorithm of the module description, in three stages: the HJB
    stage of the start, Newton's method on the coupled equations, and
    policy iteration for the scenarios on which Newton's method stalls or
    uses its budget. The solver holds Python options only. One iteration of
    Newton's method on the coupled equations builds and factorises a dense
    Jacobian per node and scenario, and the other two stages solve a
    bordered tridiagonal system. By default the solver reads the convergence flags
    on the host after every iteration, one synchronisation each.

    A game on which five line searches of Newton's method have failed is
    handed over to the policy iteration. If that does not solve it either,
    Newton's method resumes where it stopped and uses the rest of its
    budget. The policy iteration is skipped when a host read has shown that
    Newton's method solved every scenario without a handover. Without such a
    read, inside `torch.func.vmap` or with `check_interval` above
    `max_iter`, both stages run their `max_iter` iterations, which changes
    no result.

    A game that no stage has solved after `max_iter` iterations each is
    returned from Newton's method as it is, with `status.converged` false.
    The status counts the iterations of Newton's method on the coupled
    equations, plus those of the policy iteration for a game that reached
    it. For a game that the policy iteration solved, only the iterations of
    Newton's method before the handover are counted. With several nodes, a
    scenario has converged when all its nodes have, and its count and its
    residual are the largest of its nodes.

    Args:
        max_iter: Maximum number of iterations of each stage, at least 1.
        tol: Positive tolerance on the residual of the discrete system.
        hjb_start: Initial relative value for the HJB stage. The default
            `"zero"` starts from zero. With `"running_cost"` the solver
            starts from the Hamiltonian's running cost minus its spatial
            mean. This can help on fine grids at low volatility. Both
            choices start the ergodic constant at zero and use the same
            `density_guess` for the coupling cost.
        check_interval: Number of iterations between two host reads of the
            convergence flags, at least 1. The result does not depend on it.
        cuda_graph: Whether each stage captures the `check_interval`
            iterations between two checkpoints once as a CUDA graph and
            replays it for every later full block. The first block of a
            stage runs eagerly, as the warm-up that PyTorch asks for before
            a capture, and so does a last block shorter than
            `check_interval`. The graph is used on a CUDA device only, and
            not when autograd records the solve or a `torch.func` transform
            wraps it. The solver then runs eagerly, so the option never
            changes what a solve can do. The result equals the eager one up
            to rounding (see the module description).
        validate: Whether to warn when the grid truncates a stationary
            density, that is when the density at an end of the grid
            exceeds $10^{-3}$ of its largest value
            (`ErgodicResult.relative_boundary_density`). The check reads
            one value on the host after the solve. It is skipped inside
            `torch.func` transforms, where no value can be read.

    Raises:
        TypeError: If an option has the wrong type.
        ValueError: If an option is out of range.

    Example:
        The stationary regime of the inventory game with a congestion cost.

        >>> import torch
        >>> from meanflux import (
        ...     ErgodicProblem, ErgodicSolver, Grid, LocalCouplingCost,
        ...     OrderRateHamiltonian,
        ... )
        >>> problem = ErgodicProblem(
        ...     hamiltonian=OrderRateHamiltonian(1.0, 0.5, 4.0, dtype=torch.float64),
        ...     grid=Grid(lower=-6.0, upper=8.0, size=81),
        ...     demand=0.8,
        ...     volatility=0.5,
        ...     coupling_cost=LocalCouplingCost(2.0, dtype=torch.float64),
        ... )
        >>> result = ErgodicSolver(tol=1e-10).solve(problem)
        >>> bool(result.status.converged)
        True
        >>> result.density.shape, result.ergodic_constant.shape
        (torch.Size([1, 81]), torch.Size([1]))
    """

    def __init__(
        self,
        *,
        max_iter: int = 100,
        tol: float = 1e-8,
        hjb_start: Literal["zero", "running_cost"] = "zero",
        check_interval: int = 1,
        cuda_graph: bool = False,
        validate: bool = False,
    ) -> None:
        """Check and store the options."""
        super().__init__()
        validate_count(max_iter, "max_iter", minimum=1)
        if not isinstance(hjb_start, str):
            raise TypeError(
                f"Expected hjb_start to be a str, got {type(hjb_start).__name__}."
            )
        if hjb_start not in ("zero", "running_cost"):
            raise ValueError(
                f"Expected hjb_start to be 'zero' or 'running_cost', got {hjb_start!r}."
            )
        validate_count(check_interval, "check_interval", minimum=1)
        for name, flag in (("cuda_graph", cuda_graph), ("validate", validate)):
            if not isinstance(flag, bool):
                raise TypeError(
                    f"Expected {name} to be a bool, got {type(flag).__name__}."
                )
        self.max_iter = max_iter
        self.hjb_start = hjb_start
        self.tol = positive_float(tol, "tol")
        self.check_interval = check_interval
        self.cuda_graph = cuda_graph
        self.validate = validate

    def extra_repr(self) -> str:
        """Show the options."""
        start = "" if self.hjb_start == "zero" else f"hjb_start={self.hjb_start!r}, "
        return (
            f"max_iter={self.max_iter}, tol={self.tol}, {start}"
            f"check_interval={self.check_interval}, cuda_graph={self.cuda_graph}, "
            f"validate={self.validate}"
        )

    def forward(self, problem: ErgodicProblem) -> ErgodicResult:
        """Solve the discrete ergodic system of `problem`.

        Args:
            problem: The ergodic game to solve.

        Returns:
            The value function, the stationary density and the order rate,
            shape `(*batch, V, Nx)`, the ergodic constant, shape
            `(*batch, V)`, all in the dtype of the problem, and the
            convergence status per scenario.

        Raises:
            TypeError: If `problem` is not an `ErgodicProblem`.
            ValueError: If `problem` has a network, whose couplings between
                the nodes this solver does not compute.

        Warns:
            UserWarning: With `validate`, if the grid truncates the
                stationary density of a node.
        """
        if not isinstance(problem, ErgodicProblem):
            raise TypeError(
                "Expected problem to be an ErgodicProblem, "
                f"got {type(problem).__name__}."
            )
        if problem.network is not None:
            raise ValueError(
                "ErgodicSolver solves independent nodes, and the problem has "
                "a network. Solve it with GaussSeidelSolver(ErgodicSolver())."
            )
        system = _System.of(problem)
        unknowns, status = self._solve_coupled(system, self._solve_hjb(system))
        size = problem.grid.size
        value = unknowns[..., :size]
        dtype = problem.demand.dtype
        result = ErgodicResult(
            value=value.to(dtype),
            density=system.stationary_density(value).to(dtype),
            order_rate=system.order_rate(value).to(dtype),
            ergodic_constant=unknowns[..., size].to(dtype),
            status=ConvergenceStatus(
                converged=status.converged.all(dim=-1),
                num_iterations=status.num_iterations.amax(dim=-1),
                residual=status.residual.amax(dim=-1),
            ),
        )
        if self.validate and not transform_active():
            warn_if_truncated(
                result.relative_boundary_density(),
                problem.grid,
                density="stationary density",
                result="ErgodicResult",
            )
        return result

    def _solve_hjb(self, system: "_System") -> torch.Tensor:
        r"""Return the solution of the HJB equations at the start density.

        This is the start of the coupled stage, $(u, \lambda)$ of shape
        `(*batch, V, Nx + 1)`.
        """
        residual = partial(system.hjb, density=system.start_density())
        (unknowns, _), *_ = self._iterate(
            partial(_hjb_step, system, residual),
            partial(self._first_state, residual, system.initial_value(self.hjb_start)),
        )
        return unknowns

    def _solve_coupled(
        self, system: "_System", start: torch.Tensor
    ) -> tuple[torch.Tensor, ConvergenceStatus]:
        """Solve the coupled equations from `start`.

        Newton's method runs until every game has converged or has been
        handed over. The policy iteration then starts again from `start`,
        with the games that Newton's method solved without a handover frozen
        at their solutions. If it leaves a game unsolved, Newton's method
        resumes with the rest of its budget.

        A game that was handed over takes the policy iterate if that
        converges, even if Newton's method, kept running by the other games
        of the batch, has solved it as well. What a game returns then
        depends neither on the other games nor on `check_interval`.

        Args:
            system: The discrete system.
            start: Start of both methods, shape `(*batch, V, Nx + 1)`.

        Returns:
            The unknowns and the status per node and scenario.
        """

        def first_state() -> tuple[_State, ConvergenceStatus]:
            state, status = self._first_state(system.equations, start)
            none = torch.zeros_like(status.num_iterations)
            return (*state, none, none), status

        newton = partial(_newton_step, system)
        state, status, count, stopped = self._iterate(
            newton,
            first_state,
            finished=lambda *state: state[-1].converged | _handed_over(state[2]),
        )
        kept = status.converged & ~_handed_over(state[2])
        # The checkpoint has read that every game has finished. A second
        # read tells whether one was handed over, if there was time for it.
        if stopped and (count < _FAILED_SEARCHES or bool(kept.all())):
            return state[0], status
        (iterate, _), policy, _, solved = self._iterate(
            partial(_policy_step, system),
            partial(
                self._first_state,
                system.equations,
                torch.where(kept.unsqueeze(-1), state[0], start),
            ),
        )
        if stopped and not solved and count < self.max_iter:
            reached = (state, status)
            state, status, _, _ = self._iterate(
                newton,
                lambda: reached,
                max_iter=self.max_iter - count,
                finished=lambda *state: state[-1].converged | policy.converged,
            )
        unknowns, _, _, before = state
        return (
            torch.where(policy.converged.unsqueeze(-1), iterate, unknowns),
            ConvergenceStatus(
                converged=policy.converged | status.converged,
                num_iterations=policy.num_iterations
                + torch.where(policy.converged, before, status.num_iterations),
                residual=torch.where(
                    policy.converged, policy.residual, status.residual
                ),
            ),
        )

    def _first_state(
        self, residual: _Residual, unknowns: torch.Tensor
    ) -> tuple[_State, ConvergenceStatus]:
        """Return `unknowns` with their equations, and the status there."""
        equations = residual(unknowns)
        status = ConvergenceStatus.start(_size(equations), tol=self.tol)
        return (unknowns, equations), status

    def _iterate(
        self,
        step: Callable[..., _State],
        start: Callable[[], tuple[_State, ConvergenceStatus]],
        *,
        max_iter: int | None = None,
        finished: Callable[..., torch.Tensor] | None = None,
    ) -> tuple[_State, ConvergenceStatus, int, bool]:
        """Run `iterate_in_blocks` with the options of the solver."""
        return iterate_in_blocks(
            step,
            _residual,
            start,
            max_iter=self.max_iter if max_iter is None else max_iter,
            tol=self.tol,
            check_interval=self.check_interval,
            cuda_graph=self.cuda_graph,
            finished=finished,
        )


@dataclass(frozen=True)
class _System:
    r"""Data of the discrete ergodic system, in the working dtype.

    The unknowns $(u, \lambda)$ are packed along the last dimension, $N_x + 1$
    entries, with the node dimension before them.
    """

    problem: ErgodicProblem
    demand: torch.Tensor
    fill_factor: torch.Tensor
    diffusion: torch.Tensor
    running_cost: torch.Tensor

    @classmethod
    def of(cls, problem: ErgodicProblem) -> "_System":
        """Cast the data of `problem` to its working dtype."""
        work = working_dtype(problem.demand)
        volatility = problem.volatility.to(work)
        return cls(
            problem=problem,
            demand=problem.demand.to(work),
            fill_factor=problem.fill_factor.to(work),
            diffusion=(0.5 * volatility * volatility).unsqueeze(-1),
            running_cost=problem.hamiltonian.running_cost(problem.grid).to(work),
        )

    def initial_value(self, start: Literal["zero", "running_cost"]) -> torch.Tensor:
        r"""Return the initial $(u, \lambda)$ with zero spatial mean and $\lambda=0$."""
        problem = self.problem
        if start == "running_cost":
            relative = self.running_cost - self.running_cost.mean(dim=-1, keepdim=True)
            return F.pad(
                relative.expand(
                    *problem.batch_shape, problem.num_nodes, problem.grid.size
                ),
                (0, 1),
            )
        return self.demand.new_zeros(
            (*problem.batch_shape, problem.num_nodes, problem.grid.size + 1)
        )

    def start_density(self) -> torch.Tensor:
        """Return the density that the solve starts from.

        The guess of the problem, and without one the uniform density of
        mass one.
        """
        problem, grid = self.problem, self.problem.grid
        shape = (*problem.batch_shape, problem.num_nodes, grid.size)
        guess = problem.density_guess
        if guess is None:
            return self.demand.new_full(shape, 1.0 / (grid.size * grid.spacing))
        return guess.to(self.demand.dtype).expand(shape)

    def hjb(self, unknowns: torch.Tensor, density: torch.Tensor) -> torch.Tensor:
        r"""Return the HJB equations and $h \sum_i u_i$ at $(u, \lambda)$ for $m$."""
        return self._hjb(unknowns, density)

    def equations(self, unknowns: torch.Tensor) -> torch.Tensor:
        """Return the HJB equations at the stationary density of the policy."""
        return self._hjb(unknowns, None)

    def stationary_density(self, value: torch.Tensor) -> torch.Tensor:
        """Return the stationary density of the policy of `value`."""
        forward, backward = one_sided_differences(
            value, spacing=self.problem.grid.spacing
        )
        upward, downward = self.problem.hamiltonian.upwind_drifts(
            forward, backward, self.demand, self.fill_factor
        )
        return self._detailed_balance(upward, downward)

    def order_rate(self, value: torch.Tensor) -> torch.Tensor:
        """Return the optimal order rate at the central difference of `value`."""
        forward, backward = one_sided_differences(
            value, spacing=self.problem.grid.spacing
        )
        rate: torch.Tensor = self.problem.hamiltonian.order_rate(
            0.5 * (forward + backward), self.fill_factor
        )
        return rate

    def hjb_direction(
        self, unknowns: torch.Tensor, equations: torch.Tensor
    ) -> torch.Tensor:
        r"""Return the Newton direction of the HJB equations for a given density.

        The bordered tridiagonal solve of the module description. The
        direction does not depend on the density that the coupling cost
        reads, which enters through `equations` only.

        Args:
            unknowns: $(u, \lambda)$, shape `(*batch, V, Nx + 1)`.
            equations: The HJB equations and the normalisation at
                `unknowns`, of the same shape.

        Returns:
            The direction $-J^{-1} R$, of the same shape.
        """
        grid = self.problem.grid
        forward, backward = one_sided_differences(
            unknowns[..., :-1], spacing=grid.spacing
        )
        upward, downward = self.problem.hamiltonian.upwind_drifts(
            forward, backward, self.demand, self.fill_factor
        )
        lower, diagonal, upper = upwind_generator(
            upward, downward, self.diffusion, spacing=grid.spacing
        )
        mode = _log_density(lower, upper).argmax(dim=-1, keepdim=True)
        points = torch.arange(grid.size, device=unknowns.device)
        held = points == mode
        hjb, normalisation = -equations[..., :-1], -equations[..., -1:]
        solutions = solve_tridiagonal(
            torch.where(held, 0.0, -lower),
            torch.where(held, 1.0, -diagonal),
            torch.where(held, 0.0, -upper),
            torch.where(held, 0.0, torch.stack([hjb, torch.ones_like(hjb)])),
        )
        # Equation k reads lower_k dv_{k-1} + upper_k dv_{k+1} = dlambda - hjb_k.
        rates = torch.where(held, lower, 0.0), torch.where(held, upper, 0.0)
        flux = (
            rates[0] * F.pad(solutions[..., :-1], (1, 0))
            + rates[1] * F.pad(solutions[..., 1:], (0, 1))
        ).sum(dim=-1, keepdim=True)
        at_mode = torch.where(held, hjb, 0.0).sum(dim=-1, keepdim=True)
        constant = (at_mode + flux[0]) / (1.0 + flux[1])
        relative = solutions[0] - constant * solutions[1]
        shift = normalisation / (grid.spacing * grid.size) - relative.mean(
            dim=-1, keepdim=True
        )
        return torch.cat([relative + shift, constant], dim=-1)

    def _hjb(
        self, unknowns: torch.Tensor, density: torch.Tensor | None
    ) -> torch.Tensor:
        """Return the HJB equations with the normalisation.

        The coupling cost reads `density`, or the stationary density of the
        policy of the value when it is `None`.
        """
        problem = self.problem
        spacing = problem.grid.spacing
        relative, constant = unknowns[..., :-1], unknowns[..., -1:]
        forward, backward = one_sided_differences(relative, spacing=spacing)
        numerical, upward, downward = (
            problem.hamiltonian.numerical_hamiltonian_and_drifts(
                forward, backward, self.demand, self.fill_factor
            )
        )
        cost = self.running_cost
        if problem.coupling_cost is not None:
            if density is None:
                density = self._detailed_balance(upward, downward)
            cost = cost + problem.coupling_cost(density, grid=problem.grid).to(
                cost.dtype
            )
        hjb = (
            constant
            - self.diffusion * (forward - backward) / spacing
            + numerical
            - cost
        )
        normalisation = spacing * relative.sum(dim=-1, keepdim=True)
        return torch.cat([hjb, normalisation], dim=-1)

    def _detailed_balance(
        self, upward: torch.Tensor, downward: torch.Tensor
    ) -> torch.Tensor:
        r"""Return the stationary density of the generator of the drifts.

        The logarithms of $a_j / b_{j+1}$ are summed from the lower end and
        shifted by their largest value before the exponential, so that no
        product overflows. A density far below the largest one rounds to
        zero.
        """
        spacing = self.problem.grid.spacing
        lower, _, upper = upwind_generator(
            upward, downward, self.diffusion, spacing=spacing
        )
        log_density = _log_density(lower, upper)
        weights = torch.exp(log_density - log_density.amax(dim=-1, keepdim=True))
        return weights / (spacing * weights.sum(dim=-1, keepdim=True))


def _log_density(lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    r"""Return the logarithm of the stationary density, up to a constant shift.

    Detailed balance gives $m_{j+1} / m_j = a_j / b_{j+1}$, with the rates
    $a$ on the super-diagonal and $b$ on the sub-diagonal of the generator.
    The logarithms of the ratios are summed from the lower end.
    """
    ratios = torch.log(upper[..., :-1]) - torch.log(lower[..., 1:])
    return F.pad(ratios.cumsum(dim=-1), (1, 0))


def _size(equations: torch.Tensor) -> torch.Tensor:
    """Return the largest absolute equation per node and scenario."""
    return equations.abs().amax(dim=-1)


def _residual(
    unknowns: torch.Tensor, equations: torch.Tensor, *counts: torch.Tensor
) -> torch.Tensor:
    """Return the residual of the state of an iteration, the size of its equations."""
    return _size(equations)


def _handed_over(failures: torch.Tensor) -> torch.Tensor:
    """Tell which games Newton's method hands over to the policy iteration."""
    return failures >= _FAILED_SEARCHES


def _jacobian(residual: _Residual, unknowns: torch.Tensor) -> torch.Tensor:
    """Return the Jacobian of `residual` at `unknowns`, one column per unknown.

    The columns are the Jacobian-vector products along the unit vectors,
    computed together under `torch.func.vmap`. The result has shape
    `(*batch, V, n, n)` for unknowns of shape `(*batch, V, n)`. A product
    along a unit vector moves that unknown of every node and scenario at
    once, which gives the column of each of them because the equations of
    a node read no unknown of another.

    A unit vector is broadcast to the shape of the unknowns as a view. Inside
    an outer `torch.func.vmap` it is added to zeros instead, so that it is
    batched like the unknowns, as the in-place steps of the operators of
    `meanflux.numerics` require of a primal and its tangent.
    """
    size = unknowns.shape[-1]
    basis = torch.eye(size, dtype=unknowns.dtype, device=unknowns.device)
    tangents = basis.reshape(size, *(1,) * (unknowns.dim() - 1), size)
    zeros = torch.zeros_like(unknowns) if vmap_active() else None

    def column(tangent: torch.Tensor) -> torch.Tensor:
        along = tangent.expand_as(unknowns) if zeros is None else zeros + tangent
        derivative: torch.Tensor = torch.func.jvp(residual, (unknowns,), (along,))[1]
        return derivative

    return torch.func.vmap(column)(tangents).movedim(0, -1)


def _direction(
    residual: _Residual, unknowns: torch.Tensor, equations: torch.Tensor
) -> torch.Tensor:
    """Return the Newton direction at `unknowns`, where `residual` is `equations`."""
    jacobian = _jacobian(residual, unknowns)
    solution: torch.Tensor = torch.linalg.solve_ex(
        jacobian, -equations.unsqueeze(-1)
    ).result
    return solution.squeeze(-1)


def _damped_step(
    residual: _Residual,
    direction: torch.Tensor,
    unknowns: torch.Tensor,
    equations: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the Newton step shortened by the line search.

    Every step length is tried at once, along a new leading dimension, and
    the choice per node and scenario is gathered from it. The lengths are made on the
    device, since copying them from the host would synchronise.

    Returns:
        The next unknowns, their equations, and per node and scenario
        whether the search found an acceptable step length.
    """
    powers = torch.arange(_STEP_LENGTHS, dtype=unknowns.dtype, device=unknowns.device)
    lengths = powers.neg().exp2().reshape(-1, *(1,) * unknowns.dim())
    candidates = unknowns + lengths * direction
    candidate_equations = residual(candidates)
    merit = 0.5 * equations.square().sum(dim=-1)
    merits = 0.5 * candidate_equations.square().sum(dim=-1)
    chosen, found = armijo_index(merit, merits, lengths)
    index = chosen.reshape(1, *chosen.shape, 1)
    return (
        candidates.gather(0, index.expand(1, *unknowns.shape)).squeeze(0),
        candidate_equations.gather(0, index.expand(1, *equations.shape)).squeeze(0),
        found,
    )


def _hjb_step(
    system: _System,
    residual: _Residual,
    unknowns: torch.Tensor,
    equations: torch.Tensor,
    status: ConvergenceStatus,
) -> _State:
    """Take one Newton step on the HJB equations of the unconverged games.

    Args:
        system: The discrete system.
        residual: Its HJB equations at a fixed density.
        unknowns: The iterate, shape `(*batch, V, Nx + 1)`.
        equations: The equations at the iterate, of the same shape.
        status: Status per node and scenario.

    Returns:
        The next iterate and its equations.
    """
    direction = system.hjb_direction(unknowns, equations)
    iterate, residuals, _ = _damped_step(residual, direction, unknowns, equations)
    return status.freeze(unknowns, iterate), status.freeze(equations, residuals)


def _newton_step(
    system: _System,
    unknowns: torch.Tensor,
    equations: torch.Tensor,
    failures: torch.Tensor,
    before: torch.Tensor,
    status: ConvergenceStatus,
) -> _State:
    """Take one Newton step on the coupled equations of the unconverged games.

    Args:
        system: The discrete system.
        unknowns: The iterate, shape `(*batch, V, Nx + 1)`.
        equations: The equations at the iterate, of the same shape.
        failures: Number of failed line searches, shape `(*batch, V)`.
        before: Number of iterations before the handover to the policy
            iteration, of the same shape.
        status: Status per node and scenario.

    Returns:
        The next iterate, its equations, and the two counts.
    """
    direction = _direction(system.equations, unknowns, equations)
    iterate, residuals, found = _damped_step(
        system.equations, direction, unknowns, equations
    )
    running = ~status.converged
    return (
        status.freeze(unknowns, iterate),
        status.freeze(equations, residuals),
        failures + (running & ~found),
        before + (running & ~_handed_over(failures)),
    )


def _policy_step(
    system: _System,
    unknowns: torch.Tensor,
    equations: torch.Tensor,
    status: ConvergenceStatus,
) -> _State:
    """Take one policy iteration on the unconverged games.

    The HJB equation is linearised at `unknowns` with the coupling cost
    frozen at the stationary density of their policy, and the full step is
    taken.

    Returns:
        The next iterate and its equations.
    """
    iterate = unknowns + system.hjb_direction(unknowns, equations)
    return (
        status.freeze(unknowns, iterate),
        status.freeze(equations, system.equations(iterate)),
    )
