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
as in the finite-horizon scheme.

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
solution. From a uniform density $m_0$ the solver first solves the HJB
equation with the coupling cost frozen at $m_0$, again by Newton's method
on $(u, \lambda)$, which is Howard's policy iteration (Bokanowski, Maroso
and Zidani, 2009), and starts the coupled iteration from its solution. A
game without a coupling cost is then already solved. The solver stops on
the largest absolute value of the equations of each stage and freezes
converged scenarios with `meanflux.core.ConvergenceStatus`, so a batched
solve returns what each scenario returns alone.

The Jacobian has $(N_x + 1)^2$ entries per scenario. Building it holds
about 15 such matrices at its peak, which for 201 grid points is about
5 MB per scenario in float64. The dense solve costs
$O(N_x^3)$ operations per scenario and iteration, which suits grids of a
few hundred points. Gradients flow through every step of the unrolled
iteration.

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
Newton's method runs first and keeps every scenario it solves. A scenario
that neither method solves is returned from Newton's method.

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

import torch
import torch.nn.functional as F

from meanflux.core._transforms import vmap_active
from meanflux.core._validation import positive_float, validate_count
from meanflux.core.convergence import ConvergenceStatus
from meanflux.core.ergodic import ErgodicProblem, ErgodicResult
from meanflux.core.precision import working_dtype
from meanflux.core.solver_base import Solver
from meanflux.numerics.operators import one_sided_differences, upwind_generator

__all__ = ["ErgodicSolver"]

# Number of step lengths of the line search, 1 down to 2^-9.
_STEP_LENGTHS = 10
# Sufficient decrease of the Armijo condition (Nocedal and Wright, 2006).
_ARMIJO = 1e-4

_Residual = Callable[[torch.Tensor], torch.Tensor]
# A step maps the unknowns and their equations to the next ones.
_Step = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


class ErgodicSolver(Solver[ErgodicProblem, ErgodicResult]):
    r"""Newton's method on the value, the stationary density and the ergodic constant.

    The algorithm of the module description, in three stages: the HJB
    stage of the start, Newton's method on the coupled equations, and
    policy iteration for the scenarios that Newton's method leaves
    unsolved. The solver holds Python options only. One iteration of any
    stage builds and factorises a dense Jacobian per scenario, so by
    default the solver reads the convergence flags on the host after every
    iteration, one synchronisation each.

    The policy iteration is skipped when a host read has shown that
    Newton's method solved every scenario. Without such a read, inside
    `torch.func.vmap` or with `check_interval` above `max_iter`, it runs
    its `max_iter` iterations on frozen scenarios, which changes no result.

    A scenario that no stage has solved after `max_iter` iterations each is
    returned from Newton's method as it is, with `status.converged` false.
    The status counts the iterations of Newton's method on the coupled
    equations, plus those of the policy iteration for a scenario that
    reached it.

    Args:
        max_iter: Maximum number of iterations of each stage, at least 1.
        tol: Positive tolerance on the residual of the discrete system.
        check_interval: Number of iterations between two host reads of the
            convergence flags, at least 1. The result does not depend on it.

    Raises:
        TypeError: If an option is not a Python number of the right kind.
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
        self, *, max_iter: int = 100, tol: float = 1e-8, check_interval: int = 1
    ) -> None:
        """Check and store the options."""
        super().__init__()
        validate_count(max_iter, "max_iter", minimum=1)
        validate_count(check_interval, "check_interval", minimum=1)
        self.max_iter = max_iter
        self.tol = positive_float(tol, "tol")
        self.check_interval = check_interval

    def extra_repr(self) -> str:
        """Show the options."""
        return (
            f"max_iter={self.max_iter}, tol={self.tol}, "
            f"check_interval={self.check_interval}"
        )

    def forward(self, problem: ErgodicProblem) -> ErgodicResult:
        """Solve the discrete ergodic system of `problem`.

        Args:
            problem: The ergodic game to solve.

        Returns:
            The value function, the stationary density and the order rate,
            shape `(*batch, 1, Nx)`, the ergodic constant, shape
            `(*batch, 1)`, all in the dtype of the problem, and the
            convergence status per scenario.

        Raises:
            TypeError: If `problem` is not an `ErgodicProblem`.
        """
        if not isinstance(problem, ErgodicProblem):
            raise TypeError(
                "Expected problem to be an ErgodicProblem, "
                f"got {type(problem).__name__}."
            )
        system = _System.of(problem)
        uniform = system.uniform_density()
        start, _, _ = self._newton(
            lambda unknowns: system.hjb(unknowns, uniform), system.zero_value()
        )
        unknowns, status, solved = self._newton(system.equations, start)
        if not solved:
            unknowns, status = self._policy_iteration(system, start, unknowns, status)
        size = problem.grid.size
        value = unknowns[..., :size]
        dtype = problem.demand.dtype
        return ErgodicResult(
            value=value.to(dtype),
            density=system.stationary_density(value).to(dtype),
            order_rate=system.order_rate(value).to(dtype),
            ergodic_constant=unknowns[..., size].to(dtype),
            status=status,
        )

    def _newton(
        self, residual: _Residual, unknowns: torch.Tensor
    ) -> tuple[torch.Tensor, ConvergenceStatus, bool]:
        """Run damped Newton iterations on `residual` from `unknowns`."""
        return self._iterate(
            partial(_damped_step, residual), unknowns, residual(unknowns)
        )

    def _policy_iteration(
        self,
        system: "_System",
        start: torch.Tensor,
        unknowns: torch.Tensor,
        status: ConvergenceStatus,
    ) -> tuple[torch.Tensor, ConvergenceStatus]:
        """Solve again, from `start`, the scenarios Newton's method left unsolved.

        A scenario that `status` reports as converged enters at its solution
        and stays frozen there. The others enter at `start`, and take the
        policy iterate only if it converges.

        Args:
            system: The discrete system.
            start: Start of Newton's method, shape `(*batch, 1, Nx + 1)`.
            unknowns: Last iterate of Newton's method, of the same shape.
            status: Status of Newton's method.

        Returns:
            The unknowns and the status of the two stages together.
        """
        initial = status.freeze(unknowns, start)
        iterate, policy, _ = self._iterate(
            partial(_policy_step, system), initial, system.equations(initial)
        )
        solved = policy.converged
        return (
            torch.where(solved[..., None, None], iterate, unknowns),
            ConvergenceStatus(
                converged=solved,
                num_iterations=status.num_iterations + policy.num_iterations,
                residual=torch.where(solved, policy.residual, status.residual),
            ),
        )

    def _iterate(
        self, step: _Step, unknowns: torch.Tensor, equations: torch.Tensor
    ) -> tuple[torch.Tensor, ConvergenceStatus, bool]:
        """Iterate `step` from `unknowns`, where the equations are `equations`.

        Returns:
            The last iterate, its status, and whether a host read has shown
            that every scenario converged.
        """
        status = ConvergenceStatus.start(_size(equations), tol=self.tol)
        solved = False
        for iteration in range(self.max_iter):
            next_unknowns, next_equations = step(unknowns, equations)
            unknowns = status.freeze(unknowns, next_unknowns)
            equations = status.freeze(equations, next_equations)
            status = status.update(_size(equations), tol=self.tol)
            solved = status.should_stop(iteration, check_interval=self.check_interval)
            if solved:
                break
        return unknowns, status, solved


@dataclass(frozen=True)
class _System:
    r"""Data of the discrete ergodic system, in the working dtype.

    The unknowns $(u, \lambda)$ are packed along the last dimension, $N_x + 1$
    entries, with the node dimension of size one before them.
    """

    problem: ErgodicProblem
    demand: torch.Tensor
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
            diffusion=(0.5 * volatility * volatility).unsqueeze(-1),
            running_cost=problem.hamiltonian.running_cost(problem.grid).to(work),
        )

    def zero_value(self) -> torch.Tensor:
        r"""Return $(u, \lambda) = (0, 0)$."""
        grid = self.problem.grid
        return self.demand.new_zeros((*self.problem.batch_shape, 1, grid.size + 1))

    def uniform_density(self) -> torch.Tensor:
        """Return the uniform density of mass one."""
        grid = self.problem.grid
        return self.demand.new_full(
            (*self.problem.batch_shape, 1, grid.size), 1.0 / (grid.size * grid.spacing)
        )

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
            forward, backward, self.demand
        )
        return self._detailed_balance(upward, downward)

    def order_rate(self, value: torch.Tensor) -> torch.Tensor:
        """Return the optimal order rate at the central difference of `value`."""
        forward, backward = one_sided_differences(
            value, spacing=self.problem.grid.spacing
        )
        rate: torch.Tensor = self.problem.hamiltonian.order_rate(
            0.5 * (forward + backward)
        )
        return rate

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
                forward, backward, self.demand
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
        ratios = torch.log(upper[..., :-1]) - torch.log(lower[..., 1:])
        potential = F.pad(ratios.cumsum(dim=-1), (1, 0))
        weights = torch.exp(potential - potential.amax(dim=-1, keepdim=True))
        return weights / (spacing * weights.sum(dim=-1, keepdim=True))


def _size(equations: torch.Tensor) -> torch.Tensor:
    """Return the largest absolute equation per scenario."""
    return equations.abs().amax(dim=(-2, -1))


def _jacobian(residual: _Residual, unknowns: torch.Tensor) -> torch.Tensor:
    """Return the Jacobian of `residual` at `unknowns`, one column per unknown.

    The columns are the Jacobian-vector products along the unit vectors,
    computed together under `torch.func.vmap`. The result has shape
    `(*batch, 1, n, n)` for unknowns of shape `(*batch, 1, n)`.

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
    residual: _Residual, unknowns: torch.Tensor, equations: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the Newton step shortened by the line search, and its equations.

    Every step length is tried at once, along a new leading dimension, and
    the choice per scenario is gathered from it. The lengths are made on the
    device, since copying them from the host would synchronise.
    """
    direction = _direction(residual, unknowns, equations)
    powers = torch.arange(_STEP_LENGTHS, dtype=unknowns.dtype, device=unknowns.device)
    lengths = powers.neg().exp2().reshape(-1, *(1,) * unknowns.dim())
    candidates = unknowns + lengths * direction
    candidate_equations = residual(candidates)
    merit = 0.5 * equations.square().sum(dim=(-2, -1))
    merits = 0.5 * candidate_equations.square().sum(dim=(-2, -1))
    steps = lengths.reshape(-1, *(1,) * merit.dim())
    accepted = merits <= (1.0 - 2.0 * _ARMIJO * steps) * merit
    lowest = torch.nan_to_num(merits, nan=torch.inf).argmin(dim=0)
    chosen = torch.where(
        accepted.any(dim=0), accepted.to(torch.int8).argmax(dim=0), lowest
    )
    index = chosen.reshape(1, *chosen.shape, 1, 1)
    return (
        candidates.gather(0, index.expand(1, *unknowns.shape)).squeeze(0),
        candidate_equations.gather(0, index.expand(1, *equations.shape)).squeeze(0),
    )


def _policy_step(
    system: _System, unknowns: torch.Tensor, equations: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the policy iterate after `unknowns`, and its equations.

    The HJB equation is linearised at `unknowns` with the coupling cost
    frozen at the stationary density of their policy, and the full step is
    taken.
    """
    density = system.stationary_density(unknowns[..., :-1])
    direction = _direction(
        lambda point: system.hjb(point, density), unknowns, equations
    )
    step = unknowns + direction
    return step, system.equations(step)
