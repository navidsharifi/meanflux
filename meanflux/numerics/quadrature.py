r"""Integrals of grid functions and of the density on a uniform grid.

The upwind schemes of MeanFlux read grid point $x_i$ as the cell
$[x_i - h/2, x_i + h/2]$ and the density as constant on each cell, which is
the reading under which the implicit Fokker-Planck step conserves the mass
$h \sum_i m_i$ (see `meanflux.numerics.operators`). The integrals here use the
same reading, so a mass computed here is the mass the scheme conserves.

An integral of a grid function $y$ is the composite midpoint rule on the
cells,

$$
\int y(x) \, dx \approx h \sum_{i=0}^{n-1} y_i ,
$$

which is second-order accurate, and much more accurate for a function that
decays smoothly to zero at both ends of the domain (Trefethen and Weideman,
2014). An expectation $\int f \, m \, dx$ is the midpoint rule of the
product $f m$.

Shortage risk needs integrals of the density below a threshold $a$, for
example the stockout probability at $a = 0$. The threshold is rarely a grid
point. The lower partial moment of order $k$ (Bawa, 1975; Fishburn, 1977),

$$
\mathrm{LPM}_k(a) = \int_{-\infty}^{a} (a - x)^k \, m(x) \, dx ,
$$

is computed exactly for the cell-constant density, at every threshold.
Cell $i$ contributes $m_i \int (a - x)^k \, dx$ over the part of the cell
below $a$, so $\mathrm{LPM}_0$ is continuous and piecewise linear in $a$, and
$\mathrm{LPM}_1$ is continuously differentiable with
$\mathrm{LPM}_1' = \mathrm{LPM}_0$. Order 0 at $a = 0$ is the stockout
probability $P(X \le 0)$ and order 1 the expected backlog $E[X^-]$.

References:
    V. S. Bawa (1975). Optimal rules for ordering uncertain prospects.
    *Journal of Financial Economics*, 2(1), 95-121.

    P. C. Fishburn (1977). Mean-risk analysis with risk associated with
    below-target returns. *The American Economic Review*, 67(2), 116-126.

    L. N. Trefethen and J. A. C. Weideman (2014). The exponentially
    convergent trapezoidal rule. *SIAM Review*, 56(3), 385-458.
"""

import torch

from meanflux.core._validation import (
    finite_float,
    positive_float,
    validate_count,
    validate_tensors,
)
from meanflux.core.grid import Grid
from meanflux.core.precision import working_dtype

__all__ = ["lower_partial_moment", "midpoint"]


def midpoint(values: torch.Tensor, *, spacing: float) -> torch.Tensor:
    r"""Integrate a grid function by the composite midpoint rule on the cells.

    The rule is $h \sum_i y_i$ along the last dimension, the integral of the
    function that is constant on each cell $[x_i - h/2, x_i + h/2]$. Applied
    to a density it gives the mass that the upwind Fokker-Planck step
    conserves, and applied to $f m$ the expectation of $f$. The routine is
    differentiable, never synchronises the device with the host, and
    computes in the `meanflux.core.working_dtype` of its input.

    Args:
        values: Grid function $y$, shape `(*batch, n)`.
        spacing: Grid spacing $h$, a positive Python number, for example
            `Grid.spacing`.

    Returns:
        The integrals, shape `batch`, with the device and dtype of `values`.

    Raises:
        TypeError: If `values` is not a real floating-point tensor, or
            `spacing` is not a Python real number.
        ValueError: If `values` has no dimension, or `spacing` is not
            finite and positive.

    Example:
        The mass of a density and the mean of the state under it.

        >>> import torch
        >>> from meanflux import Grid
        >>> from meanflux.numerics import midpoint
        >>> grid = Grid(lower=-1.0, upper=1.0, size=5)
        >>> x = grid.points(dtype=torch.float64)
        >>> density = torch.tensor([0.2, 0.4, 0.8, 0.4, 0.2], dtype=torch.float64)
        >>> midpoint(density, spacing=grid.spacing)
        tensor(1., dtype=torch.float64)
        >>> midpoint(x * density, spacing=grid.spacing)
        tensor(0., dtype=torch.float64)
    """
    spacing = positive_float(spacing, "spacing")
    validate_tensors(values)
    work = values.to(working_dtype(values))
    return torch.sum(work, dim=-1).mul_(spacing).to(values.dtype)


def lower_partial_moment(
    density: torch.Tensor,
    threshold: torch.Tensor | float,
    *,
    grid: Grid,
    order: int = 0,
) -> torch.Tensor:
    r"""Return the lower partial moment of a density below a threshold.

    The moment is $\int_{-\infty}^{a} (a - x)^k \, m(x) \, dx$ for the
    density $m$ that is constant on each cell $[x_i - h/2, x_i + h/2]$ of
    the grid. It is exact for that density at every threshold $a$, whether
    or not $a$ is a grid point. A threshold below the first cell gives zero,
    and order 0 at a threshold above the last cell gives the mass of
    `midpoint`.

    The threshold broadcasts against the batch dimensions of the density,
    so one threshold can serve every node and time, or each node can have
    its own. The routine is differentiable with respect to the density and
    a tensor threshold. At a cell face, the derivative of order 0 in the
    threshold is the density of the cell on the left. The routine never
    synchronises the device with the host, and computes in the
    `meanflux.core.working_dtype` of the density. Its temporaries have the
    shape `(*threshold.shape, n)`.

    Args:
        density: Cell values $m_i$, shape `(*batch, n)` with `n` the size of
            the grid.
        threshold: Threshold $a$, a finite Python number or a tensor whose
            shape broadcasts against `batch`, with the dtype and device of
            `density`.
        grid: Grid of the density.
        order: Order $k \ge 0$. Order 0 gives the probability below $a$,
            order 1 the expected shortfall $E[(a - X)^+]$.

    Returns:
        The moments, with the broadcast shape of `batch` and the threshold,
        and the device and dtype of `density`.

    Raises:
        TypeError: If `density` is not a real floating-point tensor, `grid`
            is not a `Grid`, `order` is not a Python integer, or the
            threshold is neither a Python real number nor a tensor of the
            dtype of `density`.
        ValueError: If `density` has no dimension or a last dimension other
            than `grid.size`, `order` is negative, a Python threshold is not
            finite, or a tensor threshold is on another device or does not
            broadcast against `batch`.

    Example:
        The stockout probability and the expected backlog on a grid that
        has no point at zero.

        >>> import torch
        >>> from meanflux import Grid
        >>> from meanflux.numerics import lower_partial_moment
        >>> grid = Grid(lower=-1.25, upper=1.25, size=6)
        >>> density = torch.full((6,), 1.0 / 3.0, dtype=torch.float64)
        >>> lower_partial_moment(density, 0.0, grid=grid)
        tensor(0.5000, dtype=torch.float64)
        >>> lower_partial_moment(density, 0.0, grid=grid, order=1)
        tensor(0.3750, dtype=torch.float64)
    """
    _validate(density, threshold, grid, order)
    dtype = working_dtype(density)
    points = grid.points(dtype=dtype, device=density.device)
    half = 0.5 * grid.spacing
    if isinstance(threshold, torch.Tensor):
        distance = threshold.to(dtype).unsqueeze(-1) - points
    else:
        distance = float(threshold) - points
    # The part of cell i below the threshold is [x_i - h/2, min(x_i + h/2, a)].
    # On it, a - x runs from `lower_end` to `upper_end`. A full cell takes
    # the width h itself, so that order 0 sums to the mass of `midpoint`.
    zero = distance.new_zeros(())
    upper_end = torch.where(distance > -half, distance + half, zero)
    full = distance > half
    weight = upper_end.masked_fill(full, grid.spacing)
    if order:
        # (upper^(k+1) - lower^(k+1)) / (k+1), written as the width times a
        # sum of products of nonnegative numbers, without cancellation.
        lower_end = torch.where(full, distance - half, zero)
        power = upper_end
        total = upper_end + lower_end
        for _ in range(order - 1):
            power = power * upper_end
            total = torch.addcmul(power, lower_end, total)
        weight = torch.mul(weight, total).div_(order + 1)
    moment = torch.matmul(density.to(dtype).unsqueeze(-2), weight.unsqueeze(-1))
    return moment[..., 0, 0].to(density.dtype)


def _validate(
    density: torch.Tensor, threshold: torch.Tensor | float, grid: Grid, order: int
) -> None:
    """Check the arguments of `lower_partial_moment`, using metadata only."""
    if not isinstance(grid, Grid):
        raise TypeError(f"Expected grid to be a Grid, got {type(grid).__name__}.")
    validate_count(order, "order", minimum=0)
    validate_tensors(density)
    if density.shape[-1] != grid.size:
        raise ValueError(
            f"Expected density of last dimension grid.size = {grid.size}, "
            f"got {density.shape[-1]}."
        )
    if not isinstance(threshold, torch.Tensor):
        finite_float(threshold, "threshold")
        return
    if threshold.dtype != density.dtype:
        raise TypeError(
            f"Expected threshold of dtype {density.dtype}, got {threshold.dtype}."
        )
    if threshold.device != density.device:
        raise ValueError(
            f"Expected threshold on {density.device}, got {threshold.device}."
        )
    try:
        torch.broadcast_shapes(density.shape[:-1], threshold.shape)
    except RuntimeError as error:
        raise ValueError(f"Batch shapes do not broadcast: {error}") from error
