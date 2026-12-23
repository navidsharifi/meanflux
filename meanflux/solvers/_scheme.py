r"""Discrete system of the finite-horizon mean field game.

The solvers of `meanflux.core.FiniteHorizonProblem` share one
discretisation, the scheme of Achdou and Capuzzo-Dolcetta (2010) with the
implicit steps of `meanflux.numerics.hjb_step` and
`meanflux.numerics.fokker_planck_step`. `_Scheme` holds the data of a
problem in its working dtype and the operations on whole trajectories that
both `meanflux.FixedPointSolver` and `meanflux.NewtonSolver` need: the
backward sweep of the HJB equation, the forward sweep of the Fokker-Planck
equation, the cost that the HJB equation reads, the residual of the
discrete system, the order rate and the density that a solve starts from.

References:
    Y. Achdou and I. Capuzzo-Dolcetta (2010). Mean field games: numerical
    methods. *SIAM Journal on Numerical Analysis*, 48(3), 1136-1162.
"""

from dataclasses import dataclass, replace

import torch

from meanflux.core.finite_horizon import FiniteHorizonProblem
from meanflux.core.precision import working_dtype
from meanflux.numerics._tridiagonal_product import transposed_product
from meanflux.numerics.operators import one_sided_differences, upwind_generator
from meanflux.numerics.time_steps import fokker_planck_step, hjb_step

# Dimensions of a time-first equation reduced to one residual per scenario:
# time, node and grid.
_REDUCED_DIMS = (0, -2, -1)


@dataclass(frozen=True)
class _Scheme:
    """Tensors and grids of one solve, in the working dtype.

    Trajectories have shape `(*batch, V, Nt + 1, Nx)`. Routines that work on
    one time point take `(*batch, V, Nx)`, so a computation over all time
    points at once moves the time dimension in front, where the per-node
    coefficients broadcast against it. The demand and the fill factor are
    held time first, shape `(T, *batch, V)` with `T` one or `Nt + 1`.
    """

    problem: FiniteHorizonProblem
    initial: torch.Tensor
    terminal: torch.Tensor
    demand: torch.Tensor
    fill_factor: torch.Tensor
    diffusion: torch.Tensor
    running_cost: torch.Tensor
    newton_iterations: int

    @classmethod
    def of(cls, problem: FiniteHorizonProblem, *, newton_iterations: int) -> "_Scheme":
        """Cast the data of `problem` to its working dtype."""
        work = working_dtype(problem.initial_density)
        shape = (*problem.batch_shape, problem.num_nodes, problem.grid.size)
        volatility = problem.volatility.to(work)
        return cls(
            problem=problem,
            initial=problem.initial_density.to(work).expand(shape),
            terminal=problem.terminal_cost.to(work).expand(shape),
            demand=_time_first(problem.demand.to(work)),
            fill_factor=_time_first(problem.fill_factor.to(work)),
            diffusion=0.5 * volatility * volatility,
            running_cost=problem.hamiltonian.running_cost(problem.grid).to(work),
            newton_iterations=newton_iterations,
        )

    @property
    def trajectory_shape(self) -> tuple[int, ...]:
        """Shape `(*batch, V, Nt + 1, Nx)` of a trajectory."""
        *batch, nodes, size = self.initial.shape
        return (*batch, nodes, self.problem.time_grid.size, size)

    def start_density(self) -> torch.Tensor:
        """Return the density that a solve starts from, a trajectory.

        Without a guess it is the initial density held at every time point,
        a view. With `problem.density_guess` it is the guess from $t_1$ on,
        after the initial density at $t_0$, a copy of one trajectory. The
        FP equations of the residual start from the density at $t_0$, so a
        start that differed from the initial density there would go
        unnoticed.
        """
        guess = self.problem.density_guess
        held = self.initial.unsqueeze(-2)
        if guess is None:
            return held.expand(self.trajectory_shape)
        *batch, nodes, points, size = self.trajectory_shape
        later = guess[..., 1:, :].to(self.initial.dtype)
        return torch.cat([held, later.expand(*batch, nodes, points - 1, size)], dim=-2)

    def stacked(self, count: int) -> "_Scheme":
        """Return the scheme of `count` copies of every scenario.

        The copies form a new leading batch dimension, as views, so the
        sweeps and the equations take trajectories of shape
        `(count, *batch, V, Nt + 1, Nx)`.
        """
        return replace(
            self,
            initial=self.initial.expand(count, *self.initial.shape),
            terminal=self.terminal.expand(count, *self.terminal.shape),
            demand=self.demand.unsqueeze(1),
            fill_factor=self.fill_factor.unsqueeze(1),
        )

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
                    demand=_at_step(self.demand, index),
                    diffusion=self.diffusion,
                    step_size=self.problem.time_grid.step_size,
                    spacing=self.problem.grid.spacing,
                    fill_factor=_at_step(self.fill_factor, index),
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
                    demand=_at_step(self.demand, index),
                    diffusion=self.diffusion,
                    step_size=self.problem.time_grid.step_size,
                    spacing=self.problem.grid.spacing,
                    fill_factor=_at_step(self.fill_factor, index),
                )
            )
        return torch.stack(densities, dim=-2)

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

    def hjb_equations(
        self, value: torch.Tensor, density: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        r"""Return the HJB equations of every time step, time first.

        Equation $n$ is the implicit step from $t_{n+1}$ to $t_n$ with all
        its terms on the left, in units per time, for
        $n = 0, \dots, N_t - 1$. The second output holds the upward drift,
        the downward drift and the diffusion at $u^n$, the inputs of
        `meanflux.numerics.upwind_generator`.
        """
        spacing = self.problem.grid.spacing
        diffusion = self.diffusion.unsqueeze(-1)
        cost = self.cost(density)
        values = self.time_first(value)
        steps = self.problem.time_grid.steps
        forward, backward = one_sided_differences(values[:-1], spacing=spacing)
        numerical, upward, downward = (
            self.problem.hamiltonian.numerical_hamiltonian_and_drifts(
                forward, backward, self.demand[:steps], self.fill_factor[:steps]
            )
        )
        equations = (
            (values[:-1] - values[1:]) / self.problem.time_grid.step_size
            - diffusion * (forward - backward) / spacing
            + numerical
            - cost
        )
        return equations, (upward, downward, diffusion)

    def _hjb_residual_and_generator(
        self, value: torch.Tensor, density: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Return the HJB residual per scenario and the upwind generator at `value`."""
        equations, rates = self.hjb_equations(value, density)
        residual = equations.abs().amax(dim=_REDUCED_DIMS)
        # Freed here, so that the equations are not alive next to the generator.
        del equations
        generator = upwind_generator(*rates, spacing=self.problem.grid.spacing)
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
        rate = self.problem.hamiltonian.order_rate(
            0.5 * (forward + backward), self.fill_factor
        )
        return self.time_last(rate)


def _time_first(path: torch.Tensor) -> torch.Tensor:
    """Return a path with its time dimension in front, a scalar as shape `(1, 1)`."""
    return path.reshape(1, 1) if path.dim() == 0 else path.movedim(-1, 0)


def _at_step(path: torch.Tensor, index: int) -> torch.Tensor:
    """Return the value of a time-first path at time point `index`.

    A constant path has one time point, which serves every step.
    """
    return path[min(index, path.shape[0] - 1)]
