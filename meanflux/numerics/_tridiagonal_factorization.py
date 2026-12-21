r"""Factorisation of tridiagonal matrices for repeated solves.

`meanflux.numerics.solve_tridiagonal` eliminates the matrix and the
right-hand side together. An iteration that solves with the same matrices
many times, such as the Krylov products of `meanflux.NewtonSolver`, repeats
the work on the matrix in every solve. `factor_tridiagonal` does that work
once and keeps what a right-hand side needs, and
`solve_factored_tridiagonal` then solves $A x = d$ or $A^\top x = d$ by
substitution, as `torch.linalg.lu_factor` and `torch.linalg.lu_solve` do
for dense matrices.

The factorisation follows the two phases of the solver. With the rows
divided by their diagonal entries, $\hat a_i x_{i-1} + x_i + \hat c_i x_{i+1}
= \hat d_i$, a level of parallel cyclic reduction with stride $s$ replaces
the right-hand side by

$$
\hat d_i' = \frac{\hat d_i - \hat a_i \hat d_{i-s} - \hat c_i \hat d_{i+s}}
{\beta_i} , \qquad
\beta_i = 1 - \hat a_i \hat c_{i-s} - \hat c_i \hat a_{i+s} .
$$

The division is not needed level by level. With $\hat d_i = \sigma_i e_i$,
where $\sigma_i = 1 / b_i$ at the start and $\sigma_i' = \sigma_i / \beta_i$
after a level, the same step reads

$$
e_i' = e_i + \tilde a_i \, e_{i-s} + \tilde c_i \, e_{i+s} , \qquad
\tilde a_i = - \hat a_i \frac{\sigma_{i-s}}{\sigma_i} , \quad
\tilde c_i = - \hat c_i \frac{\sigma_{i+s}}{\sigma_i} ,
$$

which starts from the right-hand side itself, $e = d$, and takes two tensor
operations per level instead of eight. The scale $\sigma$ is applied once,
together with the pivots of the Thomas algorithm on the reduced systems,

$$
p_i = \frac{1}{1 - \hat a_i c_{i-1}^*} , \qquad c_i^* = \hat c_i \, p_i ,
\qquad q_i = \hat a_i \, p_i ,
$$

whose forward sweep is $f_i = \sigma_i p_i e_i - q_i f_{i-1}$ and whose
backward sweep is $x_i = f_i - c_i^* x_{i+1}$, one operation per row each
instead of three and one. The factorisation therefore stores two arrays per
reduction level and three for the Thomas phase, $(2 \ell + 3) \, n$ numbers
per system with $\ell$ levels.

The solve is a product of linear maps, $A^{-1} = U^{-1} F \, P \, S_\ell
\cdots S_1$, with $S_j$ the reduction levels, $P$ the scaling and $F$ and
$U^{-1}$ the two sweeps. Its transpose applies the transposed maps in the
reverse order, so one factorisation serves $A$ and $A^\top$ at the same
cost, as the `adjoint` keyword of `torch.linalg.lu_solve` does. The
implicit Fokker-Planck step solves with the transpose of the matrix of the
HJB step, and both then share their factors.

The number of reduction levels follows the rule of the solver, from the
number of systems and the device. Neither phase pivots, and both are stable
for the matrices that are diagonally dominant by rows (Higham, 2002,
Section 9.5), which the monotone schemes of MeanFlux produce.

References:
    N. J. Higham (2002). *Accuracy and Stability of Numerical Algorithms*,
    2nd edition. SIAM.

    R. W. Hockney and C. R. Jesshope (1981). *Parallel Computers:
    Architecture, Programming and Algorithms*. Adam Hilger.
"""

import math
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn.functional as F

from meanflux.core._validation import validate_tensors
from meanflux.core.precision import working_dtype
from meanflux.numerics._tridiagonal_product import transposed_product
from meanflux.numerics.tridiagonal import _layout, _reduction_levels, _reorder

__all__ = [
    "TridiagonalFactorization",
    "factor_tridiagonal",
    "solve_factored_tridiagonal",
]

# Leading dimensions of both factor tensors, ahead of the batch dimensions.
_FACTOR_DIMS = 3
# Positions of the arrays of the Thomas phase along dimension 0.
_SCALE, _FORWARD, _BACKWARD = 0, 1, 2


@dataclass(frozen=True)
class TridiagonalFactorization:
    r"""A batch of tridiagonal matrices and their factors.

    The result of `factor_tridiagonal`. The three diagonals are kept as
    they were given, since the derivatives of a solve are taken with respect
    to them. The factors are constants of the solve, in the layout of the
    solver: the rows of a system ahead of its batch dimensions.

    Attributes:
        lower: Sub-diagonal $a$, broadcastable to `(*batch, n)`.
        diagonal: Diagonal $b$, broadcastable to `(*batch, n)`.
        upper: Super-diagonal $c$, broadcastable to `(*batch, n)`.
        reductions: Coefficients $\tilde a$ and $\tilde c$ of every
            reduction level, shape `(levels, 2, n, *batch)`.
        thomas: Scale $\sigma p$ and multipliers $-q$ and $-c^*$ of the
            Thomas phase, shape `(3, rows, group, *batch)` for `group`
            interleaved systems of `rows` rows.
    """

    lower: torch.Tensor
    diagonal: torch.Tensor
    upper: torch.Tensor
    reductions: torch.Tensor
    thomas: torch.Tensor


def factor_tridiagonal(
    lower: torch.Tensor, diagonal: torch.Tensor, upper: torch.Tensor
) -> TridiagonalFactorization:
    r"""Factor a batch of tridiagonal matrices for repeated solves.

    The matrices are given as for `meanflux.numerics.solve_tridiagonal`.
    The factors are computed without a derivative. A solve with the result
    is differentiable with respect to the three diagonals all the same,
    through the adjoint and tangent rules of
    `solve_factored_tridiagonal`. The routine never synchronises the device
    with the host and never modifies its inputs. Half-precision inputs are
    factored in float32, see `meanflux.core.working_dtype`.

    A factorisation costs about half a solve and holds
    $(2 \ell + 3) \, n$ numbers per system, with $\ell$ the number of
    reduction levels, which is zero for a batch that fills the device and at
    most $\lceil \log_2 n \rceil$.

    Args:
        lower: Sub-diagonal $a$, shape `(*batch, n)`. `lower[..., 0]` is
            ignored.
        diagonal: Diagonal $b$, shape `(*batch, n)`.
        upper: Super-diagonal $c$, shape `(*batch, n)`. `upper[..., -1]` is
            ignored.

    Returns:
        The matrices with their factors.

    Raises:
        TypeError: If the inputs are not real floating-point tensors of one
            dtype.
        ValueError: If the inputs are on different devices, have no
            dimension, have different last dimensions, or have batch shapes
            that do not broadcast.

    Example:
        One matrix per scenario, factored once and solved for two
        right-hand sides, the second with the transposed matrices.

        >>> import torch
        >>> from meanflux.numerics._tridiagonal_factorization import (
        ...     factor_tridiagonal, solve_factored_tridiagonal,
        ... )
        >>> off = -torch.ones(64, 401, dtype=torch.float64)
        >>> factorization = factor_tridiagonal(off, 4.0 - 2.0 * off, off)
        >>> rhs = torch.rand(64, 401, dtype=torch.float64)
        >>> solve_factored_tridiagonal(factorization, rhs).shape
        torch.Size([64, 401])
        >>> solve_factored_tridiagonal(factorization, rhs, adjoint=True).shape
        torch.Size([64, 401])
    """
    _validate(lower, diagonal, upper)
    dtype = working_dtype(diagonal)
    with torch.no_grad():
        reductions, thomas = _factors(
            lower.detach().to(dtype),
            diagonal.detach().to(dtype),
            upper.detach().to(dtype),
        )
    return TridiagonalFactorization(
        lower=lower,
        diagonal=diagonal,
        upper=upper,
        reductions=reductions,
        thomas=thomas,
    )


def solve_factored_tridiagonal(
    factorization: TridiagonalFactorization,
    rhs: torch.Tensor,
    *,
    adjoint: bool = False,
) -> torch.Tensor:
    r"""Solve tridiagonal systems whose matrices are already factored.

    The solution equals that of `meanflux.numerics.solve_tridiagonal` for
    the diagonals of `factorization` up to rounding. The solve is
    differentiable with respect to the three diagonals and the right-hand
    side, in reverse and in forward mode, each derivative at the cost of one
    more substitution with the same factors. Under `torch.func.vmap` the
    mapped dimension becomes one more batch dimension. The solve never
    synchronises the device with the host and never modifies its inputs.

    Args:
        factorization: The matrices and their factors, from
            `factor_tridiagonal`.
        rhs: Right-hand side $d$, shape `(*batch, n)`, whose batch shape
            broadcasts against that of the matrices.
        adjoint: Solve $A^\top x = d$ instead, with the same factors, as
            the keyword of `torch.linalg.lu_solve` does.

    Returns:
        The solution $x$, with the broadcast batch shape of the matrices and
        `rhs`, on their device and in the dtype of the diagonal.

    Raises:
        TypeError: If `rhs` is not a real floating-point tensor of the
            dtype of the matrices.
        ValueError: If `rhs` is on another device, has another last
            dimension, or has a batch shape that does not broadcast against
            that of the matrices.
    """
    lower, diagonal, upper = (
        factorization.lower,
        factorization.diagonal,
        factorization.upper,
    )
    _validate(lower, diagonal, upper, rhs)
    dtype = factorization.thomas.dtype
    solution = _FactoredSolve.apply(
        lower.to(dtype),
        diagonal.to(dtype),
        upper.to(dtype),
        rhs.to(dtype),
        factorization.reductions,
        factorization.thomas,
        adjoint,
    )
    return cast(torch.Tensor, solution).to(diagonal.dtype)


def _validate(*tensors: torch.Tensor) -> None:
    """Check dtypes, devices and shapes, using tensor metadata only."""
    validate_tensors(*tensors)
    sizes = {tensor.shape[-1] for tensor in tensors}
    if len(sizes) != 1:
        raise ValueError(f"Expected one system size n, got sizes {sorted(sizes)}.")
    try:
        torch.broadcast_shapes(*(tensor.shape[:-1] for tensor in tensors))
    except RuntimeError as error:
        raise ValueError(f"Batch shapes do not broadcast: {error}") from error


def _table_shape(size: int, levels: int) -> tuple[int, int]:
    """Return the rows and the interleaved systems of the Thomas phase.

    After full reduction every row is a system of its own, and the phase
    is one row of `size` systems.
    """
    padded = _layout(size, levels)[1]
    group = size if levels == (size - 1).bit_length() else 1 << levels
    return padded // max(group, 1), group


def _factors(
    lower: torch.Tensor,
    diagonal: torch.Tensor,
    upper: torch.Tensor,
    levels: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Return the reduction coefficients and the Thomas factors.

    The computation is out of place and keeps the rows in the last
    dimension during the reduction, so it runs on the batched tensors of
    `torch.func.vmap` as it is. It works with $-\hat a$ and $-\hat c$,
    whose reduction needs no change of sign, and returns the multipliers
    $-q$ and $-c^*$ of the Thomas phase, which a sweep then adds.

    Args:
        lower: Sub-diagonal, shape `(*batch, n)`.
        diagonal: Diagonal, shape `(*batch, n)`.
        upper: Super-diagonal, shape `(*batch, n)`.
        levels: Number of reduction levels, chosen by the rule of the
            solver if not given.

    Returns:
        The tensors `reductions` and `thomas` of `TridiagonalFactorization`.
    """
    batch = torch.broadcast_shapes(
        *(tensor.shape[:-1] for tensor in (lower, diagonal, upper))
    )
    size = diagonal.shape[-1]
    if size == 0:
        return (
            diagonal.new_empty((0, 2, 0, *batch)),
            diagonal.new_empty((3, 0, 0, *batch)),
        )
    if levels is None:
        levels = _reduction_levels(size, math.prod(batch), diagonal.device)
    border, padded, extent = _layout(size, levels)
    margins = (border, extent - border - size)
    scale = diagonal.reciprocal().expand(*batch, size)
    negative = -scale
    # `lower[..., 0]` and `upper[..., -1]` are not part of the system.
    below = F.pad((lower * negative)[..., 1:], (1, 0))
    above = F.pad((upper * negative)[..., :-1], (0, 1))
    rows = F.pad(torch.stack([below, above, scale]), margins)
    centre = slice(border, border + size)
    coefficients = []
    for level in range(levels):
        stride = 1 << level
        before = rows[..., border - stride : border - stride + size]
        after = rows[..., border + stride : border + stride + size]
        below, above, scale = rows[..., centre].unbind(0)
        coefficients.append(
            torch.stack([below * before[2], above * after[2]]).div_(scale)
        )
        pivot = torch.addcmul(
            1.0 - below * before[1], above, after[0], value=-1.0
        ).reciprocal()
        reduced = torch.stack([below * before[0], above * after[1], scale])
        rows = F.pad(reduced.mul_(pivot), margins)
    reductions = (
        torch.stack(coefficients).movedim(-1, 2).contiguous()
        if coefficients
        else rows.new_empty((0, 2, size, *batch))
    )
    # The rows of the reduced systems, copied ahead of the batch, so that
    # the recurrence of the pivots reads one contiguous slab per row.
    table = rows[..., border : border + padded].unflatten(
        -1, _table_shape(size, levels)
    )
    below, above, scale = table.movedim((-2, -1), (1, 2)).contiguous().unbind(0)
    one = torch.ones_like(below[0])
    pivots, multipliers = [one], [above[0]]
    for row in range(1, below.shape[0]):
        pivots.append(
            torch.addcmul(one, below[row], multipliers[-1], value=-1.0).reciprocal()
        )
        multipliers.append(above[row] * pivots[-1])
    pivot = torch.stack(pivots)
    thomas = torch.stack([scale * pivot, below * pivot, torch.stack(multipliers)])
    return reductions, thomas


def _substitute(
    rhs: torch.Tensor, reductions: torch.Tensor, thomas: torch.Tensor, adjoint: bool
) -> torch.Tensor:
    r"""Solve with the factors, in place on buffers of its own.

    A solve applies the reduction levels, the scaling and the two sweeps of
    the Thomas phase to the right-hand side. The transposed solve applies
    their transposes in the reverse order: the sweeps with the multipliers
    of the other one, the scaling, and the levels from the last to the
    first, each with the coefficients of the rows that it sent to.

    Args:
        rhs: Right-hand side, shape `(*batch, n)`.
        reductions: Reduction coefficients, shape `(levels, 2, n, *batch)`.
        thomas: Thomas factors, shape `(3, rows, group, *batch)`.
        adjoint: Whether to solve with the transposed matrices.

    Returns:
        The solution, with the broadcast batch shape.
    """
    size = rhs.shape[-1]
    batch = torch.broadcast_shapes(rhs.shape[:-1], thomas.shape[_FACTOR_DIMS:])
    result = rhs.new_empty((*batch, size))
    if size == 0:
        return result
    # The rows of a factor come ahead of its batch dimensions, so a factor
    # with fewer of them than the right-hand side gets dimensions of size
    # one in between.
    missing = (1,) * (len(batch) - thomas.dim() + _FACTOR_DIMS)
    if missing:
        reductions = reductions.reshape(
            *reductions.shape[:_FACTOR_DIMS], *missing, *reductions.shape[_FACTOR_DIMS:]
        )
        thomas = thomas.reshape(
            *thomas.shape[:_FACTOR_DIMS], *missing, *thomas.shape[_FACTOR_DIMS:]
        )
    levels = reductions.shape[0]
    border, padded, extent = _layout(size, levels)
    centre = slice(border, border + size)
    source = rhs.new_zeros((extent, *batch))
    _reorder(source[centre], rhs.expand(*batch, size).movedim(-1, 0))
    target = torch.zeros_like(source) if levels else source
    table = source[border : border + padded].unflatten(0, thomas.shape[1:3])
    if adjoint:
        _sweep(table, thomas[_BACKWARD], thomas[_FORWARD][1:])
        table.mul_(thomas[_SCALE])
        for level in range(levels - 1, -1, -1):
            stride = 1 << level
            # Row i of a level sent to the rows i - stride and i + stride,
            # so row m of its transpose collects from m + stride with the
            # first coefficient of that row, and from m - stride with the
            # second. The two arrays of a level lie one after the other, so
            # a window of n rows that starts `stride` rows into the first
            # ends in the second, and the other way round. Those rows meet
            # the zero rows around the system and add nothing.
            both = reductions[level].flatten(0, 1)
            new = target[centre]
            torch.addcmul(
                source[centre],
                both[stride : stride + size],
                source[border + stride : border + stride + size],
                out=new,
            )
            new.addcmul_(
                both[size - stride : 2 * size - stride],
                source[border - stride : border - stride + size],
            )
            source, target = target, source
    else:
        for level in range(levels):
            stride = 1 << level
            new = target[centre]
            torch.addcmul(
                source[centre],
                reductions[level, 0],
                source[border - stride : border - stride + size],
                out=new,
            )
            new.addcmul_(
                reductions[level, 1],
                source[border + stride : border + stride + size],
            )
            source, target = target, source
        table = source[border : border + padded].unflatten(0, thomas.shape[1:3])
        table.mul_(thomas[_SCALE])
        _sweep(table, thomas[_FORWARD][1:], thomas[_BACKWARD][:-1])
    _reorder(result, source[centre].movedim(0, -1))
    return result


def _sweep(table: torch.Tensor, down: torch.Tensor, up: torch.Tensor) -> None:
    """Run a forward and a backward sweep over the rows of `table`, in place.

    Row `i` first gains `down[i - 1]` times the row before it, for `i` from
    1 on, and then `up[i]` times the row after it, from the last but one
    row back to the first. Both take one tensor operation per row.
    """
    rows = table.unbind(0)
    downs, ups = down.unbind(0), up.unbind(0)
    for row in range(1, len(rows)):
        rows[row].addcmul_(downs[row - 1], rows[row - 1])
    for row in range(len(rows) - 2, -1, -1):
        rows[row].addcmul_(ups[row], rows[row + 1])


def _product(
    lower: torch.Tensor,
    diagonal: torch.Tensor,
    upper: torch.Tensor,
    vector: torch.Tensor,
) -> torch.Tensor:
    r"""Return $A v$ for the tridiagonal $A$ with the given diagonals."""
    neighbours = F.pad(vector, (1, 1))
    return (
        lower * neighbours[..., :-2] + diagonal * vector + upper * neighbours[..., 2:]
    )


class _FactoredSolve(torch.autograd.Function):
    r"""Substitution with given factors, with the derivatives of the solve.

    For $A x = d$ and an upstream gradient $g$, the adjoint
    $\lambda = A^{-\top} g$ gives $\partial L / \partial d = \lambda$ and
    $\partial L / \partial A = -\lambda x^\top$ on the three diagonals. For
    the transposed system $A^\top x = d$ the adjoint is
    $\lambda = A^{-1} g$ and $\partial L / \partial A = -x \lambda^\top$.
    In forward mode the tangent of the solution solves the same system with
    the right-hand side $\dot d - \dot A x$, or $\dot d - \dot A^\top x$.
    Each is one more substitution with the same factors, which are
    constants: the matrix enters the derivatives through its diagonals.

    `forward` always runs on plain tensors, as that of the solver does, and
    works in place.
    """

    @staticmethod
    def forward(
        lower: torch.Tensor,
        diagonal: torch.Tensor,
        upper: torch.Tensor,
        rhs: torch.Tensor,
        reductions: torch.Tensor,
        thomas: torch.Tensor,
        adjoint: bool,
    ) -> torch.Tensor:
        return _substitute(rhs, reductions, thomas, adjoint)

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        lower, diagonal, upper, _, reductions, thomas, adjoint = inputs
        ctx.save_for_backward(lower, diagonal, upper, output, reductions, thomas)
        ctx.save_for_forward(lower, diagonal, upper, output, reductions, thomas)
        # A missing gradient or tangent arrives as `None` and costs nothing,
        # instead of as a tensor of zeros.
        ctx.set_materialize_grads(False)
        ctx.adjoint = adjoint
        ctx.shapes = tuple(tensor.shape for tensor in inputs[:4])

    @staticmethod
    def backward(
        ctx: Any, grad_solution: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, ...]:
        if grad_solution is None:
            return (None,) * 7
        lower, diagonal, upper, solution, reductions, thomas = ctx.saved_tensors
        multiplier = cast(
            torch.Tensor,
            _FactoredSolve.apply(
                lower,
                diagonal,
                upper,
                grad_solution,
                reductions,
                thomas,
                not ctx.adjoint,
            ),
        )
        # Entry (i, j) of the gradient of the matrix is minus the product
        # of a row factor at i and a column factor at j.
        row, column = (solution, multiplier) if ctx.adjoint else (multiplier, solution)
        negative = -row
        neighbours = F.pad(column, (1, 1))
        grads = (
            negative * neighbours[..., :-2],
            negative * column,
            negative * neighbours[..., 2:],
            multiplier,
        )
        return (
            *(
                grad.sum_to_size(shape) if needed else None
                for grad, shape, needed in zip(
                    grads, ctx.shapes, ctx.needs_input_grad, strict=False
                )
            ),
            None,
            None,
            None,
        )

    @staticmethod
    def jvp(
        ctx: Any,
        lower_tangent: torch.Tensor | None,
        diagonal_tangent: torch.Tensor | None,
        upper_tangent: torch.Tensor | None,
        rhs_tangent: torch.Tensor | None,
        *_: Any,
    ) -> torch.Tensor | None:
        lower, diagonal, upper, solution, reductions, thomas = ctx.saved_tensors
        tangents = (lower_tangent, diagonal_tangent, upper_tangent)
        residual = rhs_tangent
        if any(tangent is not None for tangent in tangents):
            below, centre, above = (
                torch.zeros_like(solution) if tangent is None else tangent
                for tangent in tangents
            )
            product = (
                transposed_product(below, centre, above, solution)
                if ctx.adjoint
                else _product(below, centre, above, solution)
            )
            residual = -product if residual is None else residual - product
        if residual is None:
            return None
        tangent = _FactoredSolve.apply(
            lower, diagonal, upper, residual, reductions, thomas, ctx.adjoint
        )
        return cast(torch.Tensor, tangent).expand_as(solution)

    @staticmethod
    def vmap(
        info: Any, in_dims: tuple[int | None, ...], *inputs: Any
    ) -> tuple[torch.Tensor, int]:
        """Map the solve over one more leading batch dimension.

        A mapped diagonal or right-hand side gets its mapped dimension
        first, and a mapped factor right after its leading dimensions,
        each followed by dimensions of size one up to the largest number
        of batch dimensions of an example, so that all of them broadcast as
        they do without `vmap`.
        """
        tensors, dims = inputs[:6], in_dims[:6]
        leading = (0, 0, 0, 0, _FACTOR_DIMS, _FACTOR_DIMS)
        trailing = (1, 1, 1, 1, 0, 0)
        rank = max(
            tensor.dim() - (dim is not None) - lead - trail
            for tensor, dim, lead, trail in zip(
                tensors, dims, leading, trailing, strict=True
            )
        )
        aligned = []
        for tensor, dim, lead, trail in zip(
            tensors, dims, leading, trailing, strict=True
        ):
            if dim is not None:
                tensor = tensor.movedim(dim, lead)
                batch = tensor.shape[lead + 1 : tensor.dim() - trail]
                tensor = tensor.reshape(
                    *tensor.shape[:lead],
                    info.batch_size,
                    *(1,) * (rank - len(batch)),
                    *tensor.shape[lead + 1 :],
                )
            aligned.append(tensor)
        return cast(torch.Tensor, _FactoredSolve.apply(*aligned, inputs[6])), 0
