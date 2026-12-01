r"""Monotone upwind operators on a uniform grid.

The finite-difference schemes of MeanFlux follow Achdou and Capuzzo-Dolcetta
(2010). On a uniform grid $x_0 < \dots < x_{n-1}$ with spacing $h$, the
gradient of a grid function $u$ enters the Hamilton-Jacobi-Bellman (HJB)
equation through the one-sided differences

$$
(D^+ u)_i = \frac{u_{i+1} - u_i}{h} , \qquad
(D^- u)_i = \frac{u_i - u_{i-1}}{h} ,
$$

and through a monotone numerical Hamiltonian $g(x_i, (D^+ u)_i, (D^- u)_i)$,
which is nonincreasing in its first difference and nondecreasing in its
second. Linearised in $u$, the scheme is the upwind discretisation of the
generator $\mathcal{L} u = b \, u' + \nu \, u''$ of a diffusion with drift $b$
and diffusion coefficient $\nu = \sigma^2 / 2$. The part of the drift that
moves the state up is $b^\uparrow = -\partial_{q_1} g \ge 0$, and the part
that moves it down is $b^\downarrow = \partial_{q_2} g \ge 0$. The discrete
generator $A$ has the entries

$$
A_{i, i+1} = \frac{b^\uparrow_i}{h} + \frac{\nu_i}{h^2} , \qquad
A_{i, i-1} = \frac{b^\downarrow_i}{h} + \frac{\nu_i}{h^2} , \qquad
A_{i, i} = -A_{i, i-1} - A_{i, i+1} .
$$

It is the generator of a continuous-time Markov chain on the grid (Kushner
and Dupuis, 2001). Its off-diagonal entries are nonnegative and its rows sum
to zero, which is the monotonicity of the scheme. For every $\Delta t > 0$
the matrix $I - \Delta t \, A$ is then an M-matrix. An implicit Euler step of
the HJB equation obeys a discrete maximum principle, and the step
$(I - \Delta t \, A^\top) m^{k+1} = m^k$ of the Fokker-Planck equation keeps
the density nonnegative and its mass $h \sum_i m_i$ unchanged (Achdou et al.,
2022).

For a smooth function, $A u = (b^\uparrow - b^\downarrow) u' + \left(\nu +
\tfrac{h}{2} (b^\uparrow + b^\downarrow)\right) u'' + O(h^2)$ away from the
ends. The scheme is first-order accurate, and its numerical diffusion grows
with $b^\uparrow + b^\downarrow$. A signed drift $b$ is therefore split into
its positive and negative parts, so that only one of the two is nonzero at a
grid point.

The grid truncates the real line and both of its ends reflect. A difference
across an end is zero, $(D^+ u)_{n-1} = (D^- u)_0 = 0$, as for the ghost
values $u_{-1} = u_0$ and $u_n = u_{n-1}$ of a homogeneous Neumann condition,
and the generator has no rate out of the grid. Each grid point stands for a
cell of width $h$, and nothing crosses the outer faces of the two end cells.

References:
    Y. Achdou and I. Capuzzo-Dolcetta (2010). Mean field games: numerical
    methods. *SIAM Journal on Numerical Analysis*, 48(3), 1136-1162.

    Y. Achdou, J. Han, J.-M. Lasry, P.-L. Lions and B. Moll (2022). Income
    and wealth distribution in macroeconomics: a continuous-time approach.
    *The Review of Economic Studies*, 89(1), 45-86.

    H. J. Kushner and P. Dupuis (2001). *Numerical Methods for Stochastic
    Control Problems in Continuous Time*, 2nd edition. Springer.
"""

import torch
import torch.nn.functional as F

from meanflux.core._validation import positive_float, validate_tensors
from meanflux.core.precision import working_dtype

__all__ = ["one_sided_differences", "upwind_generator"]


def one_sided_differences(
    values: torch.Tensor, *, spacing: float
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Return the forward and the backward differences of a grid function.

    Both differences are taken along the last dimension and have its length.
    The difference across an end of the grid is zero, so the two ends
    reflect, as the generator of `upwind_generator` does. The routine is
    differentiable, never synchronises the device with the host, and
    computes in the `meanflux.core.working_dtype` of its input.

    Args:
        values: Grid function $u$, shape `(*batch, n)` with `n >= 1`.
        spacing: Grid spacing $h$, a positive Python number, for example
            `Grid.spacing`.

    Returns:
        The pair `(forward, backward)` of $D^+ u$ and $D^- u$, each of the
        shape, device and dtype of `values`. `forward[..., -1]` and
        `backward[..., 0]` are zero.

    Raises:
        TypeError: If `values` is not a real floating-point tensor, or
            `spacing` is not a Python real number.
        ValueError: If `values` has no dimension or an empty last
            dimension, or `spacing` is not finite and positive.

    Example:
        >>> import torch
        >>> from meanflux import Grid
        >>> from meanflux.numerics import one_sided_differences
        >>> grid = Grid(lower=0.0, upper=2.0, size=5)
        >>> values = grid.points(dtype=torch.float64) ** 2
        >>> forward, backward = one_sided_differences(values, spacing=grid.spacing)
        >>> forward
        tensor([0.5000, 1.5000, 2.5000, 3.5000, 0.0000], dtype=torch.float64)
        >>> backward
        tensor([0.0000, 0.5000, 1.5000, 2.5000, 3.5000], dtype=torch.float64)
    """
    spacing = positive_float(spacing, "spacing")
    validate_tensors(values)
    if values.shape[-1] == 0:
        raise ValueError("Expected at least one grid point, got none.")
    work = values.to(working_dtype(values))
    slope = torch.sub(work[..., 1:], work[..., :-1]).div_(spacing)
    forward = F.pad(slope, (0, 1)).to(values.dtype)
    backward = F.pad(slope, (1, 0)).to(values.dtype)
    return forward, backward


def upwind_generator(
    upward_drift: torch.Tensor,
    downward_drift: torch.Tensor,
    diffusion: torch.Tensor,
    *,
    spacing: float,
    validate: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Return the monotone upwind generator of a diffusion on a uniform grid.

    The generator $A$ discretises $\mathcal{L} u = b \, u' + \nu \, u''$ with
    $b = b^\uparrow - b^\downarrow$. It moves the state from grid point $i$
    up at the rate $b^\uparrow_i / h + \nu_i / h^2$ and down at the rate
    $b^\downarrow_i / h + \nu_i / h^2$, and never out of the grid. Its three
    diagonals come in the layout of `solve_tridiagonal`, so an implicit
    Euler step of the HJB equation solves with the diagonals of
    $I - \Delta t \, A$. The Fokker-Planck operator is the transpose $A^\top$.

    The inputs broadcast against each other over their leading dimensions,
    so a diffusion coefficient per node of shape `(V, 1)` serves drifts of
    shape `(*batch, V, n)`. The routine is differentiable with respect to all
    three inputs, never synchronises the device with the host unless
    `validate` is set, and computes in the `meanflux.core.working_dtype` of
    its inputs.

    Args:
        upward_drift: Part $b^\uparrow \ge 0$ of the drift that moves the
            state up, shape `(*batch, n)` with `n >= 1`. For a signed drift
            $b$ this is its positive part, `torch.where(b > 0, b, 0.0)`.
        downward_drift: Part $b^\downarrow \ge 0$ of the drift that moves the
            state down, shape `(*batch, n)`. For a signed drift $b$ this is
            its negative part, `torch.where(b < 0, -b, 0.0)`.
        diffusion: Diffusion coefficient $\nu = \sigma^2 / 2 \ge 0$, of shape
            `(*batch, n)` or `(*batch, 1)`.
        spacing: Grid spacing $h$, a positive Python number, for example
            `Grid.spacing`.
        validate: Check that the three inputs are finite and nonnegative.
            The check reads their values, which synchronises the device with
            the host once per input.

    Returns:
        The diagonals `(lower, diagonal, upper)` of $A$, each of shape
        `(*batch, n)` with the broadcast batch shape of the inputs, and with
        their device and dtype. `lower[..., i]` is the rate from point `i`
        down to point `i - 1` and `upper[..., i]` the rate up to point
        `i + 1`. `lower[..., 0]` and `upper[..., -1]` are zero, and every row
        sums to zero up to rounding.

    Raises:
        TypeError: If the inputs are not real floating-point tensors of one
            dtype, or `spacing` is not a Python real number.
        ValueError: If the inputs are on different devices, have no
            dimension, the drifts differ in their last dimension or have
            none, the last dimension of `diffusion` is neither 1 nor that of
            the drifts, the batch shapes do not broadcast, `spacing` is not
            finite and positive, or, with `validate`, an input is negative or
            not finite.

    Example:
        An Ornstein-Uhlenbeck drift $b(x) = -x$ with $\nu = 1/2$. The rows
        of the generator sum to zero.

        >>> import torch
        >>> from meanflux import Grid
        >>> from meanflux.numerics import upwind_generator
        >>> grid = Grid(lower=-4.0, upper=4.0, size=81)
        >>> drift = -grid.points(dtype=torch.float64)
        >>> lower, diagonal, upper = upwind_generator(
        ...     torch.where(drift > 0, drift, 0.0),
        ...     torch.where(drift < 0, -drift, 0.0),
        ...     torch.tensor([0.5], dtype=torch.float64),
        ...     spacing=grid.spacing,
        ... )
        >>> bool((lower + diagonal + upper).abs().max() < 1e-12)
        True
    """
    spacing = positive_float(spacing, "spacing")
    shape = _generator_shape(upward_drift, downward_drift, diffusion)
    if validate:
        for name, tensor in (
            ("upward_drift", upward_drift),
            ("downward_drift", downward_drift),
            ("diffusion", diffusion),
        ):
            if not bool(((tensor >= 0) & (tensor < torch.inf)).all()):
                raise ValueError(f"Expected {name} to be finite and nonnegative.")
    dtype = working_dtype(upward_drift, downward_drift, diffusion)
    scaled = torch.div(diffusion.to(dtype).expand(shape), spacing * spacing)
    upper = torch.add(scaled, upward_drift.to(dtype), alpha=1.0 / spacing)
    lower = torch.add(scaled, downward_drift.to(dtype), alpha=1.0 / spacing)
    # Both ends reflect, so no rate leads out of the grid.
    upper[..., -1] = 0.0
    lower[..., 0] = 0.0
    diagonal = torch.add(upper, lower).neg_()
    original = diffusion.dtype
    return lower.to(original), diagonal.to(original), upper.to(original)


def _generator_shape(
    upward_drift: torch.Tensor, downward_drift: torch.Tensor, diffusion: torch.Tensor
) -> torch.Size:
    """Check the inputs of `upwind_generator` and return their common shape."""
    validate_tensors(upward_drift, downward_drift, diffusion)
    sizes = {upward_drift.shape[-1], downward_drift.shape[-1]}
    if len(sizes) != 1:
        raise ValueError(
            f"Expected the drifts to share one grid size n, got sizes {sorted(sizes)}."
        )
    (size,) = sizes
    if size == 0:
        raise ValueError("Expected at least one grid point, got none.")
    if diffusion.shape[-1] not in (1, size):
        raise ValueError(
            f"Expected diffusion of last dimension 1 or {size}, "
            f"got {diffusion.shape[-1]}."
        )
    try:
        batch = torch.broadcast_shapes(
            upward_drift.shape[:-1], downward_drift.shape[:-1], diffusion.shape[:-1]
        )
    except RuntimeError as error:
        raise ValueError(f"Batch shapes do not broadcast: {error}") from error
    return torch.Size((*batch, size))
