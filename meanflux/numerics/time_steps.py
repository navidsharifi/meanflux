r"""Implicit time steps of the finite-difference scheme for mean field games.

The scheme of Achdou and Capuzzo-Dolcetta (2010) discretises the system of
`meanflux.core.FiniteHorizonProblem` by implicit Euler steps in time and a
monotone upwind discretisation in space. On the time grid
$t_n = n \, \Delta t$, the Hamilton-Jacobi-Bellman (HJB) equation runs
backward and gives $u^n$ from $u^{n+1}$ by solving

$$
\frac{u^n_i - u^{n+1}_i}{\Delta t} - \nu \, (\Delta_h u^n)_i
+ g\big((D^+ u^n)_i, (D^- u^n)_i\big) = \bar\ell_i ,
$$

where $\Delta_h$ is the second difference with reflecting ends, $g$ the
Engquist-Osher numerical Hamiltonian of `meanflux.core.Hamiltonian` and
$\bar\ell_i$ the average of the running cost over cell $i$. The equation
is nonlinear in $u^n$. Newton's method solves it, and the Jacobian of its
left-hand side is $(I - \Delta t \, A_k) / \Delta t$, where $A_k$ is the
upwind generator with the drifts $b^\uparrow = -\partial_{q_1} g$ and
$b^\downarrow = \partial_{q_2} g$ at the iterate $u_k$. A Newton iteration
therefore solves the tridiagonal system

$$
(I - \Delta t \, A_k) \, u_{k+1} = u^{n+1} + \Delta t \big( \bar\ell
- g(q_1, q_2) - b^\uparrow q_1 + b^\downarrow q_2 \big) ,
\qquad q_1 = D^+ u_k , \quad q_2 = D^- u_k ,
$$

starting from $u_0 = u^{n+1}$. Each matrix $I - \Delta t \, A_k$ is an
M-matrix, so every iterate inherits the discrete maximum principle. The
step runs a fixed number of iterations and never reads the device on the
host. Newton's method converges quadratically here, and on the MeanFlux
test problems three iterations reach rounding error at $\Delta t = 0.01$
and four at $\Delta t = 0.1$. A solver confirms convergence through the
residual of the whole discrete system.

The Fokker-Planck (FP) equation runs forward. Its step is the adjoint of
the HJB step linearised at $u^n$,

$$
(I - \Delta t \, A^\top) \, m^{n+1} = m^n ,
$$

with the generator $A$ of the optimal drifts at $u^n$. The step keeps the
density nonnegative and its mass $h \sum_i m_i$ unchanged, and pairs with
the HJB step so that the discrete system has the structure of the
continuous one.

Both steps take the grid functions with shape `(*batch, V, n)` and the
quantities per node with shape `(*batch, V)`, as the Hamiltonian does, and
broadcast them. They are differentiable through every iteration, compute in
the `meanflux.core.working_dtype` of their inputs and return the dtype of
the grid function they step.

References:
    Y. Achdou and I. Capuzzo-Dolcetta (2010). Mean field games: numerical
    methods. *SIAM Journal on Numerical Analysis*, 48(3), 1136-1162.

    Y. Achdou and M. Laurière (2020). Mean field games and applications:
    numerical aspects. In *Mean Field Games*, Lecture Notes in Mathematics
    2281, 249-307. Springer.
"""

import torch

from meanflux.core._coefficients import check_dtype_and_device
from meanflux.core._validation import positive_float, validate_count
from meanflux.core.hamiltonian_base import Hamiltonian
from meanflux.core.precision import working_dtype
from meanflux.numerics.operators import one_sided_differences, upwind_generator
from meanflux.numerics.tridiagonal import solve_tridiagonal

__all__ = ["fokker_planck_step", "hjb_step"]

_Diagonals = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def hjb_step(
    value_next: torch.Tensor,
    running_cost: torch.Tensor,
    *,
    hamiltonian: Hamiltonian,
    demand: torch.Tensor,
    diffusion: torch.Tensor,
    step_size: float,
    spacing: float,
    fill_factor: torch.Tensor | float = 1.0,
    newton_iterations: int = 4,
) -> torch.Tensor:
    r"""Take one implicit Euler step of the HJB equation, backward in time.

    Returns $u^n$ from $u^{n+1}$ after `newton_iterations` Newton
    iterations on the implicit equation (see the module description). Each
    iteration costs one tridiagonal solve per system.

    Args:
        value_next: Value function $u^{n+1}$ at the later time, shape
            `(*batch, V, n)`.
        running_cost: Cell averages $\bar\ell$ of the running cost, shape
            `(*batch, V, n)`, for example `Hamiltonian.running_cost(grid)`.
        hamiltonian: Hamiltonian of the firm.
        demand: Demand rate $D$ per node, shape `(*batch, V)`.
        diffusion: Diffusion coefficient $\nu = \sigma^2 / 2$ per node, shape
            `(*batch, V)`.
        step_size: Time step $\Delta t$, a positive Python number.
        spacing: Grid spacing $h$, a positive Python number.
        fill_factor: Fill factor $\varphi$ per node, shape `(*batch, V)`.
            Defaults to 1, no rationing.
        newton_iterations: Number of Newton iterations, at least 1. One
            iteration is the step linearised at $u^{n+1}$. The count is
            fixed to avoid a convergence check on the host. For a large
            `step_size`, the default of four may leave a large residual
            in the implicit equation. Try six iterations or a finer time grid.

    Returns:
        $u^n$, with the broadcast shape of the inputs, the device of
        `value_next` and its dtype.

    Raises:
        TypeError: If `hamiltonian` is not a `Hamiltonian`, the tensors are
            not real floating-point tensors of one dtype, a step or spacing
            is not a Python real number, or `newton_iterations` is not a
            Python integer.
        ValueError: If the tensors are on different devices, the grid
            functions have no dimension or differ in their last one, the
            batch shapes do not broadcast, a step or spacing is not finite
            and positive, or `newton_iterations < 1`.

    Example:
        One step from a zero terminal cost. At zero inventory the firm
        expects some backlog over the step, so its value is positive.

        >>> import torch
        >>> from meanflux import Grid, OrderRateHamiltonian
        >>> from meanflux.numerics import hjb_step
        >>> grid = Grid(lower=-10.0, upper=30.0, size=401)
        >>> hamiltonian = OrderRateHamiltonian(1.0, 0.1, 1.0, dtype=torch.float64)
        >>> value = hjb_step(
        ...     torch.zeros(1, grid.size, dtype=torch.float64),
        ...     hamiltonian.running_cost(grid),
        ...     hamiltonian=hamiltonian,
        ...     demand=torch.tensor([2.0], dtype=torch.float64),
        ...     diffusion=torch.tensor([0.125], dtype=torch.float64),
        ...     step_size=0.01,
        ...     spacing=grid.spacing,
        ... )
        >>> value.shape
        torch.Size([1, 401])
        >>> bool(value[0, 100] > 0)
        True
    """
    step_size = positive_float(step_size, "step_size")
    validate_count(newton_iterations, "newton_iterations", minimum=1)
    work = _validate(
        {"value_next": value_next, "running_cost": running_cost},
        hamiltonian=hamiltonian,
        demand=demand,
        diffusion=diffusion,
        fill_factor=fill_factor,
        spacing=spacing,
    )
    target, cost = value_next.to(work), running_cost.to(work)
    node = _node_inputs(demand, diffusion, fill_factor, work=work)
    value = target
    for _ in range(newton_iterations):
        forward, backward = one_sided_differences(value, spacing=spacing)
        numerical, upward, downward = hamiltonian.numerical_hamiltonian_and_drifts(
            forward, backward, node[0], node[2]
        )
        generator = upwind_generator(upward, downward, node[1], spacing=spacing)
        # g + b_up q_1 - b_down q_2, the part of the right-hand side that the
        # linearisation adds.
        linearised = torch.addcmul(
            torch.addcmul(numerical, upward, forward), downward, backward, value=-1.0
        )
        rhs = torch.add(target, cost - linearised, alpha=step_size)
        value = solve_tridiagonal(*_implicit(generator, step_size), rhs)
    return value.to(value_next.dtype)


def fokker_planck_step(
    density: torch.Tensor,
    value: torch.Tensor,
    *,
    hamiltonian: Hamiltonian,
    demand: torch.Tensor,
    diffusion: torch.Tensor,
    step_size: float,
    spacing: float,
    fill_factor: torch.Tensor | float = 1.0,
) -> torch.Tensor:
    r"""Take one implicit Euler step of the Fokker-Planck equation, forward in time.

    Returns $m^{n+1}$ from $m^n$ by one adjoint tridiagonal solve, with the
    generator of the optimal drifts at the value function $u^n$ (see the
    module description). The mass $h \sum_i m_i$ is kept up to rounding,
    and a nonnegative density stays nonnegative.

    Args:
        density: Density $m^n$ at the earlier time, shape `(*batch, V, n)`.
        value: Value function $u^n$ at the same time, shape `(*batch, V, n)`.
        hamiltonian: Hamiltonian of the firm.
        demand: Demand rate $D$ per node, shape `(*batch, V)`.
        diffusion: Diffusion coefficient $\nu = \sigma^2 / 2$ per node, shape
            `(*batch, V)`.
        step_size: Time step $\Delta t$, a positive Python number.
        spacing: Grid spacing $h$, a positive Python number.
        fill_factor: Fill factor $\varphi$ per node, shape `(*batch, V)`.
            Defaults to 1, no rationing.

    Returns:
        $m^{n+1}$, with the broadcast shape of the inputs, the device of
        `density` and its dtype.

    Raises:
        TypeError: If `hamiltonian` is not a `Hamiltonian`, the tensors are
            not real floating-point tensors of one dtype, or a step or
            spacing is not a Python real number.
        ValueError: If the tensors are on different devices, the grid
            functions have no dimension or differ in their last one, the
            batch shapes do not broadcast, or a step or spacing is not
            finite and positive.

    Example:
        The firms order up from a backlog, and the mass stays one.

        >>> import torch
        >>> from meanflux import Grid, OrderRateHamiltonian
        >>> from meanflux.numerics import fokker_planck_step, midpoint
        >>> grid = Grid(lower=-10.0, upper=30.0, size=401)
        >>> points = grid.points(dtype=torch.float64)
        >>> density = torch.exp(-0.5 * (points + 2.0) ** 2).unsqueeze(0)
        >>> density = density / midpoint(density, spacing=grid.spacing)
        >>> after = fokker_planck_step(
        ...     density,
        ...     (points - 5.0).square().unsqueeze(0),
        ...     hamiltonian=OrderRateHamiltonian(1.0, 0.1, 1.0, dtype=torch.float64),
        ...     demand=torch.tensor([2.0], dtype=torch.float64),
        ...     diffusion=torch.tensor([0.125], dtype=torch.float64),
        ...     step_size=0.1,
        ...     spacing=grid.spacing,
        ... )
        >>> round(midpoint(after, spacing=grid.spacing).item(), 12)
        1.0
    """
    step_size = positive_float(step_size, "step_size")
    work = _validate(
        {"density": density, "value": value},
        hamiltonian=hamiltonian,
        demand=demand,
        diffusion=diffusion,
        fill_factor=fill_factor,
        spacing=spacing,
    )
    node = _node_inputs(demand, diffusion, fill_factor, work=work)
    forward, backward = one_sided_differences(value.to(work), spacing=spacing)
    upward, downward = hamiltonian.upwind_drifts(forward, backward, node[0], node[2])
    generator = upwind_generator(upward, downward, node[1], spacing=spacing)
    solution = solve_tridiagonal(
        *_implicit(generator, step_size), density.to(work), adjoint=True
    )
    return solution.to(density.dtype)


def _implicit(generator: _Diagonals, step_size: float) -> _Diagonals:
    r"""Return the diagonals of $I - \Delta t \, A$ from those of $A$."""
    lower, diagonal, upper = generator
    return (
        torch.mul(lower, -step_size),
        torch.mul(diagonal, -step_size).add_(1.0),
        torch.mul(upper, -step_size),
    )


def _node_inputs(
    demand: torch.Tensor,
    diffusion: torch.Tensor,
    fill_factor: torch.Tensor | float,
    *,
    work: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | float]:
    """Cast the inputs per node and give the diffusion a grid dimension."""
    fill = (
        fill_factor.to(work) if isinstance(fill_factor, torch.Tensor) else fill_factor
    )
    return demand.to(work), diffusion.to(work).unsqueeze(-1), fill


def _validate(
    on_grid: dict[str, torch.Tensor],
    *,
    hamiltonian: Hamiltonian,
    demand: torch.Tensor,
    diffusion: torch.Tensor,
    fill_factor: torch.Tensor | float,
    spacing: float,
) -> torch.dtype:
    """Check the inputs of a step from metadata, and return the working dtype."""
    positive_float(spacing, "spacing")
    if not isinstance(hamiltonian, Hamiltonian):
        raise TypeError(
            "Expected hamiltonian to be a Hamiltonian, "
            f"got {type(hamiltonian).__name__}."
        )
    per_node = {"demand": demand, "diffusion": diffusion}
    if isinstance(fill_factor, torch.Tensor):
        per_node["fill_factor"] = fill_factor
    check_dtype_and_device(on_grid | per_node)
    if any(tensor.dim() == 0 for tensor in on_grid.values()):
        raise ValueError(
            "Expected grid functions of shape (*batch, V, n), got a scalar."
        )
    sizes = {tensor.shape[-1] for tensor in on_grid.values()}
    if len(sizes) != 1:
        raise ValueError(f"Expected one grid size, got sizes {sorted(sizes)}.")
    try:
        torch.broadcast_shapes(
            *(tensor.shape[:-1] for tensor in on_grid.values()),
            *(tensor.shape for tensor in per_node.values()),
        )
    except RuntimeError as error:
        raise ValueError(f"Batch shapes do not broadcast: {error}") from error
    return working_dtype(*on_grid.values(), *per_node.values())
