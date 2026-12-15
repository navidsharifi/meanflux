r"""Newton's method for the ergodic mean field game.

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
as in the finite-horizon scheme. The rows of $A_u$ sum to zero, so the FP
equations sum to $N_x \mu$, and the extra unknown $\mu$ vanishes at every
solution. It makes the system square, $2 N_x + 2$ equations in
$z = (u, \lambda, m, \mu)$, without dropping one of the FP equations.

`ErgodicSolver` applies Newton's method to the whole system. The Jacobian
comes from forward-mode differentiation of the equations, one
Jacobian-vector product per unknown, so it holds for every Hamiltonian
and coupling cost, kinks included, with the derivatives that the masks of
the Hamiltonian fix. Each step solves the dense system with
`torch.linalg.solve_ex`, batched over the scenarios and without a host
read. The step length is the largest of $1, 1/2, \dots, 2^{-9}$ that
satisfies the Armijo condition on the merit function
$\phi(z) = \tfrac{1}{2} \lVert R(z) \rVert^2$ of the residual $R$,
evaluated for all of them at once (Nocedal and Wright, 2006, Section 11.2).
When none does, the step with the smallest merit is taken, even if it
raises $\phi$. At a kink of the Hamiltonian the Newton direction need not
be a direction of descent, and a step that never moves would stall there.

Newton's method on the coupled system needs a start close to the
solution. From a uniform density $m_0$ the solver first solves the HJB
equation with the coupling cost frozen at $m_0$, again by Newton's method
on $(u, \lambda)$, which is Howard's policy iteration (Bokanowski, Maroso
and Zidani, 2009). It then takes the stationary density of that policy,
the solution of the linear FP equations, and starts the Newton iteration
on the coupled system from there. A game without a coupling cost is then
already solved. The solver stops on the largest absolute value of the
equations of each stage and freezes converged scenarios with
`meanflux.core.ConvergenceStatus`, so a batched solve returns what each
scenario returns alone.

The Jacobian has $(2 N_x + 2)^2$ entries per scenario. Building it holds
about eight such matrices at its peak, which for 201 grid points is about
10 MB per scenario in float64. The dense solve costs $O(N_x^3)$ operations
per scenario and iteration, which suits grids of a few hundred points.
Gradients flow through every step of the unrolled iteration.

References:
    Y. Achdou and I. Capuzzo-Dolcetta (2010). Mean field games: numerical
    methods. *SIAM Journal on Numerical Analysis*, 48(3), 1136-1162.

    O. Bokanowski, S. Maroso and H. Zidani (2009). Some convergence results
    for Howard's algorithm. *SIAM Journal on Numerical Analysis*, 47(4),
    3001-3026.

    J. Nocedal and S. J. Wright (2006). *Numerical Optimization*, 2nd
    edition. Springer.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch

from meanflux.core._transforms import vmap_active
from meanflux.core._validation import positive_float, validate_count
from meanflux.core.convergence import ConvergenceStatus
from meanflux.core.ergodic import ErgodicProblem, ErgodicResult
from meanflux.core.precision import working_dtype
from meanflux.core.solver_base import Solver
from meanflux.numerics._tridiagonal_product import transposed_product
from meanflux.numerics.operators import one_sided_differences, upwind_generator

__all__ = ["ErgodicSolver"]

# Number of step lengths of the line search, 1 down to 2^-9.
_STEP_LENGTHS = 10
# Sufficient decrease of the Armijo condition (Nocedal and Wright, 2006).
_ARMIJO = 1e-4

_Residual = Callable[[torch.Tensor], torch.Tensor]


class ErgodicSolver(Solver[ErgodicProblem, ErgodicResult]):
    r"""Newton's method on the value, the stationary density and the ergodic constant.

    The algorithm of the module description. The solver holds Python
    options only. One Newton iteration builds and factorises a dense
    Jacobian per scenario, so by default it reads the convergence flags on
    the host after every iteration, one synchronisation each, in the HJB
    stage of the start and in the coupled stage.

    A scenario that has not converged after `max_iter` iterations of the
    coupled stage is returned as it is, with `status.converged` false. The
    status counts the iterations of the coupled stage.

    Args:
        max_iter: Maximum number of Newton iterations of each stage, at
            least 1.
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
            convergence status of the coupled stage per scenario.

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
        value, _ = self._newton(
            lambda unknowns: system.hjb(unknowns, uniform[..., :-1]),
            system.zero_value(),
        )
        density = _newton_step(
            lambda unknowns: system.fokker_planck(value[..., :-1], unknowns), uniform
        )
        unknowns, status = self._newton(
            system.equations, torch.cat([value, density], dim=-1)
        )
        size = problem.grid.size
        dtype = problem.demand.dtype
        return ErgodicResult(
            value=unknowns[..., :size].to(dtype),
            density=unknowns[..., size + 1 : -1].to(dtype),
            order_rate=system.order_rate(unknowns[..., :size]).to(dtype),
            ergodic_constant=unknowns[..., size].to(dtype),
            status=status,
        )

    def _newton(
        self, residual: _Residual, unknowns: torch.Tensor
    ) -> tuple[torch.Tensor, ConvergenceStatus]:
        """Run damped Newton iterations on `residual` from `unknowns`."""
        equations = residual(unknowns)
        status = ConvergenceStatus.start(_size(equations), tol=self.tol)
        for iteration in range(self.max_iter):
            step, step_equations = _damped_step(residual, unknowns, equations)
            unknowns = status.freeze(unknowns, step)
            equations = status.freeze(equations, step_equations)
            status = status.update(_size(equations), tol=self.tol)
            if status.should_stop(iteration, check_interval=self.check_interval):
                break
        return unknowns, status


@dataclass(frozen=True)
class _System:
    r"""Data of the discrete ergodic system, in the working dtype.

    The unknowns are packed along the last dimension, $(u, \lambda)$ and
    $(m, \mu)$ of $N_x + 1$ entries each, with the node dimension of size
    one before them.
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

    @property
    def _shape(self) -> tuple[int, ...]:
        """Shape `(*batch, 1, Nx + 1)` of one half of the unknowns."""
        return (*self.problem.batch_shape, 1, self.problem.grid.size + 1)

    def zero_value(self) -> torch.Tensor:
        r"""Return $(u, \lambda) = (0, 0)$."""
        return self.demand.new_zeros(self._shape)

    def uniform_density(self) -> torch.Tensor:
        r"""Return the uniform density of mass one and $\mu = 0$."""
        grid = self.problem.grid
        density = self.demand.new_full(self._shape, 1.0 / (grid.size * grid.spacing))
        density[..., -1] = 0.0
        return density

    def hjb(self, value: torch.Tensor, density: torch.Tensor) -> torch.Tensor:
        r"""Return the HJB equations and $h \sum_i u_i$ at $(u, \lambda)$ for $m$."""
        return self._hjb_and_generator(value, density)[0]

    def fokker_planck(self, value: torch.Tensor, density: torch.Tensor) -> torch.Tensor:
        r"""Return the FP equations and $h \sum_i m_i - 1$ at $(m, \mu)$ for $u$."""
        spacing = self.problem.grid.spacing
        forward, backward = one_sided_differences(value, spacing=spacing)
        upward, downward = self.problem.hamiltonian.upwind_drifts(
            forward, backward, self.demand
        )
        generator = upwind_generator(upward, downward, self.diffusion, spacing=spacing)
        return self._fokker_planck(generator, density)

    def equations(self, unknowns: torch.Tensor) -> torch.Tensor:
        """Return every equation of the coupled system at `unknowns`."""
        middle = self.problem.grid.size + 1
        density = unknowns[..., middle:]
        hjb, generator = self._hjb_and_generator(
            unknowns[..., :middle], density[..., :-1]
        )
        return torch.cat([hjb, self._fokker_planck(generator, density)], dim=-1)

    def order_rate(self, value: torch.Tensor) -> torch.Tensor:
        """Return the optimal order rate at the central difference of `value`."""
        forward, backward = one_sided_differences(
            value, spacing=self.problem.grid.spacing
        )
        rate: torch.Tensor = self.problem.hamiltonian.order_rate(
            0.5 * (forward + backward)
        )
        return rate

    def _hjb_and_generator(
        self, value: torch.Tensor, density: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Return the HJB equations with the normalisation, and the generator at $u$."""
        problem = self.problem
        spacing = problem.grid.spacing
        cost = self.running_cost
        if problem.coupling_cost is not None:
            cost = cost + problem.coupling_cost(density, grid=problem.grid).to(
                cost.dtype
            )
        relative, constant = value[..., :-1], value[..., -1:]
        forward, backward = one_sided_differences(relative, spacing=spacing)
        numerical, upward, downward = (
            problem.hamiltonian.numerical_hamiltonian_and_drifts(
                forward, backward, self.demand
            )
        )
        hjb = (
            constant
            - self.diffusion * (forward - backward) / spacing
            + numerical
            - cost
        )
        normalisation = spacing * relative.sum(dim=-1, keepdim=True)
        generator = upwind_generator(upward, downward, self.diffusion, spacing=spacing)
        return torch.cat([hjb, normalisation], dim=-1), generator

    def _fokker_planck(
        self,
        generator: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        density: torch.Tensor,
    ) -> torch.Tensor:
        r"""Return $A^\top m + \mu$ and $h \sum_i m_i - 1$."""
        spacing = self.problem.grid.spacing
        stationary, multiplier = density[..., :-1], density[..., -1:]
        equations = transposed_product(*generator, stationary) + multiplier
        mass = spacing * stationary.sum(dim=-1, keepdim=True) - 1.0
        return torch.cat([equations, mass], dim=-1)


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


def _newton_step(residual: _Residual, unknowns: torch.Tensor) -> torch.Tensor:
    """Return one full Newton step from `unknowns`, exact for linear equations."""
    return unknowns + _direction(residual, unknowns, residual(unknowns))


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
