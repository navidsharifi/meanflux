"""Reference solutions and test problems for the MeanFlux test suite.

The routines here are deliberately simple and independent of the package,
so that a test compares the package against a different computation of the
same quantity.
"""

import math
from collections.abc import Callable, Sequence
from fractions import Fraction

import torch


def legendre_hamiltonian(
    momentum: float,
    *,
    demand: float,
    fill_factor: float,
    ordering_cost: float,
    nonnegative_orders: bool,
) -> tuple[float, float]:
    r"""Maximise $-(\varphi q - D) p - c q^2 / 2$ over the order rate numerically.

    SciPy's bounded scalar minimiser searches the order rate, on $[0, Q]$
    for nonnegative orders and on $[-Q, Q]$ otherwise, with $Q$ large
    enough to contain the maximiser. It shares no formula with the package.

    Args:
        momentum: Momentum $p$.
        demand: Demand rate $D$.
        fill_factor: Fill factor $\varphi$.
        ordering_cost: Cost $c > 0$ of ordering.
        nonnegative_orders: Whether orders must be nonnegative.

    Returns:
        The maximum $H_0(p)$ and the maximiser $q^*(p)$.
    """
    # SciPy is a test dependency only. `tools.figures` imports this module in
    # the documentation build, which does not install it.
    from scipy import optimize

    def loss(rate: float) -> float:
        return (fill_factor * rate - demand) * momentum + 0.5 * ordering_cost * rate**2

    bound = 10.0 * (1.0 + abs(fill_factor * momentum) / ordering_cost)
    lower = 0.0 if nonnegative_orders else -bound
    result = optimize.minimize_scalar(
        loss, bounds=(lower, bound), method="bounded", options={"xatol": 1e-12}
    )
    rate = float(result.x)
    if nonnegative_orders and loss(0.0) <= loss(rate):
        rate = 0.0
    return -loss(rate), rate


def engquist_osher_integral(
    slope: Callable[[float], float],
    momentum_part: Callable[[float], float],
    forward_difference: float,
    backward_difference: float,
) -> float:
    r"""Return $H_0(0) + \int_0^{q_2} (H_0')^+ + \int_0^{q_1} (H_0')^-$ by quadrature.

    This is the definition of the Engquist-Osher numerical Hamiltonian, with
    the integrals computed by `scipy.integrate.quad` instead of a closed
    form.

    Args:
        slope: $H_0'$, a function of one momentum.
        momentum_part: $H_0$, a function of one momentum.
        forward_difference: $q_1$.
        backward_difference: $q_2$.

    Returns:
        $g(q_1, q_2)$.
    """
    from scipy import integrate

    def rising(value: float) -> float:
        return max(slope(value), 0.0)

    def falling(value: float) -> float:
        return min(slope(value), 0.0)

    options = {"epsabs": 1e-13, "epsrel": 1e-13, "limit": 200}
    up = integrate.quad(rising, 0.0, backward_difference, **options)[0]
    down = integrate.quad(falling, 0.0, forward_difference, **options)[0]
    return momentum_part(0.0) + float(up) + float(down)


def cell_average(
    function: Callable[[float], float], centre: float, spacing: float
) -> float:
    """Average `function` over the cell of width `spacing` around `centre`.

    Zero is passed to `scipy.integrate.quad` as a break point when it lies
    in the cell, where the running costs of MeanFlux have their kink.

    Args:
        function: Integrand of one state.
        centre: Centre of the cell.
        spacing: Width of the cell.

    Returns:
        The average.
    """
    from scipy import integrate

    left, right = centre - spacing / 2, centre + spacing / 2
    points = [0.0] if left < 0.0 < right else None
    value = integrate.quad(
        function, left, right, points=points, epsabs=1e-14, epsrel=1e-13
    )[0]
    return float(value) / spacing


def exact_partial_moment(
    density: Sequence[float],
    threshold: float,
    *,
    lower: float,
    spacing: float,
    order: int,
) -> float:
    r"""Integrate $(a - x)^k$ against a cell-constant density in exact arithmetic.

    Cell $i$ is $[x_i - h/2, x_i + h/2]$ with $x_i = x_{\min} + i h$, and its
    part below $a$ contributes $m_i \left((a - l)^{k+1} - (a - t)^{k+1}\right)
    / (k + 1)$ with $l$ its left face and $t = \min(a, x_i + h/2)$. Every
    float is converted to a `Fraction`, so the only rounding is the final
    conversion to `float`.

    Args:
        density: Cell values $m_i$.
        threshold: Threshold $a$.
        lower: First grid point $x_{\min}$.
        spacing: Grid spacing $h$.
        order: Order $k \ge 0$.

    Returns:
        The lower partial moment, rounded once to float64.
    """
    step = Fraction(spacing)
    target = Fraction(threshold)
    total = Fraction(0)
    for index, value in enumerate(density):
        centre = Fraction(lower) + index * step
        left = centre - step / 2
        top = min(centre + step / 2, target)
        if top > left:
            total += (
                Fraction(value)
                * ((target - left) ** (order + 1) - (target - top) ** (order + 1))
                / (order + 1)
            )
    return float(total)


def gaussian_partial_moment(
    threshold: float, *, mean: float, deviation: float, order: int
) -> float:
    r"""Return the lower partial moment of order 0 or 1 of a Gaussian law.

    With $z = (a - \mu) / \sigma$, order 0 is $\Phi(z)$ and order 1 is
    $(a - \mu) \Phi(z) + \sigma \varphi(z)$.

    Args:
        threshold: Threshold $a$.
        mean: Mean $\mu$.
        deviation: Standard deviation $\sigma$.
        order: 0 or 1.

    Returns:
        The moment.
    """
    z = (threshold - mean) / deviation
    cdf = 0.5 * math.erfc(-z / math.sqrt(2.0))
    if order == 0:
        return cdf
    pdf = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return (threshold - mean) * cdf + deviation * pdf


def gaussian_density(
    points: torch.Tensor, spacing: float, *, mean: float, deviation: float
) -> torch.Tensor:
    r"""Return a Gaussian density at grid points, of mass one on the grid.

    The values are computed in float64 and rescaled so that $h \sum_i m_i$,
    the mass that the upwind Fokker-Planck step conserves, is one.

    Args:
        points: Uniform grid points, shape `(n,)`.
        spacing: Their spacing $h$.
        mean: Mean of the law.
        deviation: Standard deviation of the law.

    Returns:
        The density, with the shape, dtype and device of `points`.
    """
    centred = (points.to(torch.float64) - mean) / deviation
    density = torch.exp(-0.5 * centred * centred)
    return (density / (spacing * density.sum())).to(points.dtype)


def tridiagonal_system(
    *batch: int,
    size: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return a random tridiagonal system that is diagonally dominant by rows.

    The off-diagonals are uniform on $[-1, 1]$ and each diagonal entry exceeds
    the sum of the absolute off-diagonal entries of its row by at least one,
    which is the property that the monotone schemes of MeanFlux produce.

    Args:
        *batch: Batch shape of the system.
        size: Number of unknowns.
        device: Device of the returned tensors.
        dtype: Floating-point dtype of the returned tensors.
        seed: Seed of the random generator, for reproducible problems.

    Returns:
        `(lower, diagonal, upper, rhs)`, each of shape `(*batch, size)`, with
        `lower[..., 0]` and `upper[..., -1]` set to zero.
    """
    generator = torch.Generator().manual_seed(seed)
    shape = (*batch, size)
    lower = 2.0 * torch.rand(shape, generator=generator, dtype=torch.float64) - 1.0
    upper = 2.0 * torch.rand(shape, generator=generator, dtype=torch.float64) - 1.0
    lower[..., :1] = 0.0
    upper[..., -1:] = 0.0
    margin = 1.0 + torch.rand(shape, generator=generator, dtype=torch.float64)
    diagonal = lower.abs() + upper.abs() + margin
    rhs = torch.randn(shape, generator=generator, dtype=torch.float64)
    return tuple(  # type: ignore[return-value]
        tensor.to(device=device, dtype=dtype)
        for tensor in (lower, diagonal, upper, rhs)
    )


def upwind_coefficients(
    *batch: int,
    size: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return random drifts and diffusion coefficients for an upwind generator.

    Args:
        *batch: Batch shape of the coefficients.
        size: Number of grid points.
        device: Device of the returned tensors.
        dtype: Floating-point dtype of the returned tensors.
        seed: Seed of the random generator, for reproducible problems.

    Returns:
        `(upward_drift, downward_drift, diffusion)`. The drifts are uniform
        on $[0, 2]$ with shape `(*batch, size)`, and the diffusion is uniform
        on $[0.1, 1.1]$ with shape `(*batch, 1)`.
    """
    generator = torch.Generator().manual_seed(seed)
    shape = (*batch, size)
    upward = 2.0 * torch.rand(shape, generator=generator, dtype=torch.float64)
    downward = 2.0 * torch.rand(shape, generator=generator, dtype=torch.float64)
    diffusion = 0.1 + torch.rand((*batch, 1), generator=generator, dtype=torch.float64)
    return tuple(  # type: ignore[return-value]
        tensor.to(device=device, dtype=dtype)
        for tensor in (upward, downward, diffusion)
    )


def dense_tridiagonal(
    lower: torch.Tensor, diagonal: torch.Tensor, upper: torch.Tensor
) -> torch.Tensor:
    """Assemble the dense matrix of a batch of tridiagonal systems.

    Args:
        lower: Sub-diagonal, shape `(*batch, n)`, first entry ignored.
        diagonal: Diagonal, shape `(*batch, n)`.
        upper: Super-diagonal, shape `(*batch, n)`, last entry ignored.

    Returns:
        The matrices, shape `(*batch, n, n)`.
    """
    lower, diagonal, upper = torch.broadcast_tensors(lower, diagonal, upper)
    return (
        torch.diag_embed(diagonal)
        + torch.diag_embed(lower[..., 1:], offset=-1)
        + torch.diag_embed(upper[..., :-1], offset=1)
    )


def solve_dense(
    lower: torch.Tensor,
    diagonal: torch.Tensor,
    upper: torch.Tensor,
    rhs: torch.Tensor,
) -> torch.Tensor:
    """Solve tridiagonal systems with `torch.linalg.solve` on dense matrices.

    Args:
        lower: Sub-diagonal, shape `(*batch, n)`, first entry ignored.
        diagonal: Diagonal, shape `(*batch, n)`.
        upper: Super-diagonal, shape `(*batch, n)`, last entry ignored.
        rhs: Right-hand side, shape `(*batch, n)`.

    Returns:
        The solutions, with the broadcast shape of the inputs.
    """
    matrix = dense_tridiagonal(lower, diagonal, upper)
    batch = torch.broadcast_shapes(matrix.shape[:-2], rhs.shape[:-1])
    matrix = matrix.expand(*batch, *matrix.shape[-2:])
    rhs = rhs.expand(*batch, rhs.shape[-1])
    solution: torch.Tensor = torch.linalg.solve(matrix, rhs.unsqueeze(-1))
    return solution.squeeze(-1)


def solve_thomas(
    lower: torch.Tensor,
    diagonal: torch.Tensor,
    upper: torch.Tensor,
    rhs: torch.Tensor,
) -> torch.Tensor:
    """Solve tridiagonal systems with the Thomas algorithm.

    This is Gaussian elimination without pivoting specialised to three
    diagonals. It needs $O(n)$ work but $n$ sequential steps, each a Python
    iteration over the grid. It is vectorised over the batch only, which
    makes it a reference for accuracy and the baseline for the benchmarks.

    Args:
        lower: Sub-diagonal, shape `(*batch, n)`, first entry ignored.
        diagonal: Diagonal, shape `(*batch, n)`.
        upper: Super-diagonal, shape `(*batch, n)`, last entry ignored.
        rhs: Right-hand side, shape `(*batch, n)`.

    Returns:
        The solutions, with the broadcast shape of the inputs.
    """
    lower, diagonal, upper, rhs = torch.broadcast_tensors(lower, diagonal, upper, rhs)
    size = diagonal.shape[-1]
    upper_reduced = [upper[..., 0] / diagonal[..., 0]]
    rhs_reduced = [rhs[..., 0] / diagonal[..., 0]]
    for i in range(1, size):
        pivot = diagonal[..., i] - lower[..., i] * upper_reduced[-1]
        upper_reduced.append(upper[..., i] / pivot)
        rhs_reduced.append((rhs[..., i] - lower[..., i] * rhs_reduced[-1]) / pivot)
    solution = [rhs_reduced[-1]]
    for i in range(size - 2, -1, -1):
        solution.append(rhs_reduced[i] - upper_reduced[i] * solution[-1])
    return torch.stack(solution[::-1], dim=-1)


def upwind_matrix(
    upward_drift: torch.Tensor,
    downward_drift: torch.Tensor,
    diffusion: torch.Tensor,
    spacing: float,
) -> torch.Tensor:
    r"""Assemble the dense upwind generator of one diffusion, entry by entry.

    Each grid point $i$ sends the state up at the rate
    $b^\uparrow_i / h + \nu_i / h^2$ and down at the rate
    $b^\downarrow_i / h + \nu_i / h^2$, except across an end of the grid,
    and the diagonal entry makes the row sum to zero. The loop runs over the
    grid points in Python, so it shares no code with the vectorised routine.

    Args:
        upward_drift: Upward part of the drift, shape `(n,)`.
        downward_drift: Downward part of the drift, shape `(n,)`.
        diffusion: Diffusion coefficient, shape `(n,)`.
        spacing: Grid spacing.

    Returns:
        The generator, shape `(n, n)`, in float64.
    """
    size = upward_drift.shape[-1]
    matrix = torch.zeros(size, size, dtype=torch.float64)
    for i in range(size):
        noise = float(diffusion[i]) / spacing**2
        if i + 1 < size:
            matrix[i, i + 1] = float(upward_drift[i]) / spacing + noise
        if i > 0:
            matrix[i, i - 1] = float(downward_drift[i]) / spacing + noise
        matrix[i, i] = -matrix[i].sum()
    return matrix


def node_levels(supplier: Sequence[int | None]) -> list[int]:
    """Return the level of every node of a tree by walking up to the root.

    `SupplyNetwork` finds the levels by a breadth-first search from the root.
    This walks the chain of suppliers of each node instead.

    Args:
        supplier: Supplier of each node, `None` for the root.

    Returns:
        The distance of each node from the root.
    """
    levels = []
    for node in range(len(supplier)):
        level, current = 0, supplier[node]
        while current is not None:
            level, current = level + 1, supplier[current]
        levels.append(level)
    return levels


def looped_customer_sum(
    supplier: Sequence[int | None], values: torch.Tensor
) -> torch.Tensor:
    """Sum the values of the customers of every node, one node at a time.

    Args:
        supplier: Supplier of each node, `None` for the root.
        values: Per-node values of shape `(*batch, V)`.

    Returns:
        A tensor of the shape of `values` whose entry `v` is the sum of
        `values[..., w]` over the customers `w` of node `v`.
    """
    total = torch.zeros_like(values)
    for customer, supplier_node in enumerate(supplier):
        if supplier_node is not None:
            total[..., supplier_node] += values[..., customer]
    return total
