r"""Batched tridiagonal linear solves by hybrid parallel cyclic reduction.

Every implicit time step of the finite-difference schemes in MeanFlux
reduces to one tridiagonal system per scenario and per node. This module
solves all of them at once. Row $i$ of a system of size $n$ reads

$$
a_i \, x_{i-1} + b_i \, x_i + c_i \, x_{i+1} = d_i ,
\qquad i = 0, \dots, n - 1 ,
$$

where $a$ is the sub-diagonal, $b$ the diagonal, $c$ the super-diagonal and
$d$ the right-hand side. The four arrays have the same length $n$, so that a
stencil assembled per grid point can be passed as it is. The entries
$a_0$ and $c_{n-1}$ multiply unknowns outside the system and are ignored.

The solver combines two classical algorithms. A level $\ell$ of parallel
cyclic reduction (Hockney and Jesshope, 1981) eliminates the couplings of
every row to its neighbours at distance $2^\ell$, at once for all rows.
After $k$ levels each system has split into $2^k$ independent interleaved
systems of about $n / 2^k$ rows, which the Thomas algorithm then solves in
$n / 2^k$ sequential steps, each vectorised over all of them. Full
reduction ($k = \lceil \log_2 n \rceil$) needs no sequential step but does
$O(n \log n)$ work, while the Thomas algorithm alone ($k = 0$) does $O(n)$
work in $n$ steps. The hybrid stops reducing once there are enough
independent systems to occupy the device (Zhang, Cohen and Owens, 2010).
On a GPU the target is 512 systems per streaming multiprocessor, and on a
CPU 256 per thread. Both values were measured on the MeanFlux benchmark
workloads, the GPU value on an RTX 3050 and a Tesla T4. In float64 the
rule is at most 3% slower than the best number of levels on the first card
and 20% on the second, against 13% and 48% with 1024 systems per
multiprocessor. A solve captured in a CUDA graph aims at 128 systems per
multiprocessor instead. A replay of the graph launches its kernels at
almost no cost, so fewer levels, with less arithmetic, win there. On an
RTX 3050 the replay of 192 systems of 401 unknowns in float64 takes
0.92 ms, against 1.6 ms for the eager solve. The number of levels depends
only on shapes, on the device and on whether the current stream is being
captured, so the solve never synchronises the device with the host.
Results for different batch sizes, and for a captured and an eager solve,
can differ in the last bits, because the number of levels differs.

Every row is first divided by its diagonal entry. Both phases then work on
three arrays instead of four, in place on buffers of their own, and the
inputs are never modified. A reduction level takes eight tensor operations
and a row of the Thomas phase four, whatever the size of the batch. The
working memory is one buffer of $3 (n + 2^k)$ numbers per system without
reduction, and two such buffers with it.

Neither phase pivots. Both are stable when the matrix is diagonally
dominant by rows (Higham, 2002, Section 9.5), and every reduction level
preserves that property (Heller, 1976). The monotone schemes in MeanFlux
produce such matrices.

Note:
    On a CPU under Linux, the default thresholds of the glibc allocator
    return these buffers to the operating system after every solve, and the
    next solve takes page faults for them again. For 192 systems on 401
    points this is about 1000 page faults and a third of the time of a
    solve (2.8 ms against 2.0 ms, 4 threads, float64). Setting
    `MALLOC_TRIM_THRESHOLD_=1073741824`, `MALLOC_MMAP_THRESHOLD_=33554432`
    and `MALLOC_TOP_PAD_=268435456` in the environment keeps the buffers.
    A GPU is not affected, because PyTorch caches its device memory.

References:
    D. Heller (1976). Some aspects of the cyclic reduction algorithm for
    block tridiagonal linear systems. *SIAM Journal on Numerical Analysis*,
    13(4), 484-496.

    N. J. Higham (2002). *Accuracy and Stability of Numerical Algorithms*,
    2nd edition. SIAM.

    R. W. Hockney and C. R. Jesshope (1981). *Parallel Computers:
    Architecture, Programming and Algorithms*. Adam Hilger.

    Y. Zhang, J. Cohen and J. D. Owens (2010). Fast tridiagonal solvers on
    the GPU. *Proceedings of the 15th ACM SIGPLAN Symposium on Principles and
    Practice of Parallel Programming*, 127-136.
"""

import math
from functools import cache
from typing import Any, cast

import torch
import torch.nn.functional as F

from meanflux.core._validation import validate_tensors
from meanflux.core.precision import working_dtype

__all__ = ["solve_tridiagonal"]

_SYSTEMS_PER_MULTIPROCESSOR = 512
_CAPTURED_SYSTEMS_PER_MULTIPROCESSOR = 128
_SYSTEMS_PER_CPU_THREAD = 256

# Positions of the three arrays of a normalised system along dimension 0.
_LOWER, _UPPER, _RHS = 0, 1, 2


def solve_tridiagonal(
    lower: torch.Tensor,
    diagonal: torch.Tensor,
    upper: torch.Tensor,
    rhs: torch.Tensor,
    *,
    adjoint: bool = False,
) -> torch.Tensor:
    r"""Solve a batch of tridiagonal linear systems.

    The four inputs broadcast against each other over their leading
    dimensions, so one matrix can be shared by many right-hand sides and the
    other way round. The solve is differentiable with respect to all four
    inputs, in reverse and in forward mode. Its backward pass costs one more
    tridiagonal solve, with the transposed matrix, and does not store
    intermediate results. A forward-mode tangent (`torch.func.jvp`) costs
    one more solve with the same matrix. Under `torch.func.vmap` the mapped
    dimension becomes one more batch dimension. The solve never synchronises
    the device with the host and never modifies its inputs. Half-precision
    inputs are solved in float32 and the solution is rounded back, see
    `meanflux.core.working_dtype`.

    Args:
        lower: Sub-diagonal $a$, shape `(*batch, n)`. Entry `lower[..., i]`
            multiplies `x[..., i - 1]`, and `lower[..., 0]` is ignored.
        diagonal: Diagonal $b$, shape `(*batch, n)`.
        upper: Super-diagonal $c$, shape `(*batch, n)`. Entry `upper[..., i]`
            multiplies `x[..., i + 1]`, and `upper[..., -1]` is ignored.
        rhs: Right-hand side $d$, shape `(*batch, n)`.
        adjoint: Solve $A^\top x = d$ instead, as the keyword of
            `torch.linalg.lu_solve` does. The matrix is given as for $A$, so
            `lower` and `upper` keep their meaning. The implicit
            Fokker-Planck step of the upwind scheme solves with the transpose
            of $I - \Delta t \, A$ (see `meanflux.numerics.upwind_generator`).

    Returns:
        The solution $x$, with the broadcast batch shape of the inputs and
        their device and dtype.

    Raises:
        TypeError: If the inputs are not real floating-point tensors of one
            dtype.
        ValueError: If the inputs are on different devices, have no
            dimension, have different last dimensions, or have batch shapes
            that do not broadcast.

    Example:
        A batch of 1000 systems on 401 grid points that share one matrix.

        >>> import torch
        >>> from meanflux.numerics import solve_tridiagonal
        >>> off = -torch.ones(401, dtype=torch.float64)
        >>> rhs = torch.rand(1000, 401, dtype=torch.float64)
        >>> x = solve_tridiagonal(off, 4.0 - 2.0 * off, off, rhs)
        >>> x.shape
        torch.Size([1000, 401])
    """
    _validate(lower, diagonal, upper, rhs)
    if adjoint:
        lower, upper = _transposed(lower, upper)
    dtype = working_dtype(diagonal)
    solution = _TridiagonalSolve.apply(
        lower.to(dtype), diagonal.to(dtype), upper.to(dtype), rhs.to(dtype)
    )
    return cast(torch.Tensor, solution).to(diagonal.dtype)


def _transposed(
    lower: torch.Tensor, upper: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the sub- and super-diagonal of the transposed matrix.

    Entry `i` of the new sub-diagonal is `upper[..., i - 1]` and entry `i`
    of the new super-diagonal is `lower[..., i + 1]`, so the ignored entries
    stay ignored. It is the one place the shift is written.
    """
    return F.pad(upper, (1, 0))[..., :-1], F.pad(lower, (0, 1))[..., 1:]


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


@cache
def _target_systems(
    device_type: str, device_index: int | None, captured: bool = False
) -> int:
    """Return the number of independent systems that occupies a device.

    A solve captured in a CUDA graph launches its kernels at almost no cost
    when the graph is replayed, so its time follows the arithmetic, and it
    aims at fewer systems per multiprocessor than an eager solve, which
    pays for every launch.
    """
    if device_type == "cuda":
        properties = torch.cuda.get_device_properties(device_index)
        per_unit = (
            _CAPTURED_SYSTEMS_PER_MULTIPROCESSOR
            if captured
            else _SYSTEMS_PER_MULTIPROCESSOR
        )
        return per_unit * properties.multi_processor_count
    return _SYSTEMS_PER_CPU_THREAD * torch.get_num_threads()


def _reduction_levels(
    size: int, systems: int, device: torch.device, captured: bool | None = None
) -> int:
    """Return the number of reduction levels before the Thomas phase.

    By default a solve on a CUDA device asks the current stream whether it
    is being captured in a CUDA graph, which is a host-side query and no
    synchronisation.
    """
    if captured is None:
        captured = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    target = _target_systems(device.type, device.index, captured)
    return _levels_for_target(size, systems, target)


def _levels_for_target(size: int, systems: int, target: int) -> int:
    """Return the fewest levels that give `target` independent systems.

    Each level doubles the number of independent systems, and full reduction
    is the most there can be. `tools/tridiagonal_levels.py` calls this with
    other targets to test the rule.
    """
    full = (size - 1).bit_length()
    needed = (-(-target // max(systems, 1)) - 1).bit_length()
    return min(full, needed)


def _normalized_rows(
    lower: torch.Tensor,
    diagonal: torch.Tensor,
    upper: torch.Tensor,
    rhs: torch.Tensor,
    rows: torch.Tensor,
    scratch: torch.Tensor,
    border: int,
) -> None:
    r"""Divide every row by its diagonal entry and store the result in `rows`.

    Row $i$ becomes $\hat a_i x_{i-1} + x_i + \hat c_i x_{i+1} = \hat d_i$.
    The three arrays $\hat a$, $\hat c$ and $\hat d$ are stored along the
    first dimension and the rows along the second, ahead of the batch
    dimensions. A sweep over the rows then reads one contiguous slab of all
    systems per step, and the neighbours of all rows at a fixed distance are
    one slice. Row $i$ is stored at position `border + i`. Every other
    position holds zeros, which is the identity row $x = 0$, so a row can
    read a neighbour outside the system.

    The inputs are first copied into this layout and then divided in
    place. A copy that changes the memory order is about twice as fast on
    a CPU as a multiplication that does (3.8 against 7.7 ms for 6400 x 401
    numbers in float64).

    Args:
        lower: Sub-diagonal, broadcastable to `(*batch, n)`.
        diagonal: Diagonal, broadcastable to `(*batch, n)`.
        upper: Super-diagonal, broadcastable to `(*batch, n)`.
        rhs: Right-hand side, broadcastable to `(*batch, n)`.
        rows: Zero tensor of shape `(3, extent, *batch)`, written in place.
        scratch: Tensor of shape `(n, *batch)`, overwritten.
        border: Position of row 0 in `rows`.
    """
    size = diagonal.shape[-1]
    shape = (*rows.shape[2:], size)
    centre = rows[:, border : border + size]
    # `lower[..., 0]` and `upper[..., -1]` are not part of the system, so
    # their slots keep the zero they were created with.
    _reorder(centre[_LOWER, 1:], lower.expand(shape).movedim(-1, 0)[1:])
    _reorder(centre[_UPPER, :-1], upper.expand(shape).movedim(-1, 0)[:-1])
    _reorder(centre[_RHS], rhs.expand(shape).movedim(-1, 0))
    _reorder(scratch, diagonal.expand(shape).movedim(-1, 0))
    centre.mul_(scratch.reciprocal_())


def _reorder(target: torch.Tensor, source: torch.Tensor) -> None:
    """Copy `source` into `target` when the two differ in memory order.

    Both get a leading dimension of size one. For two-dimensional tensors
    PyTorch otherwise takes a single-threaded transpose, which was slower
    than its general copy in the measured cases (0.08 against 0.02 ms for
    192 x 401 numbers and 4.3 against 2.2 ms for 6400 x 401, float64 on 4
    threads). The general copy loses only for very large batches of very
    small systems (15 against 9 ms for 100000 x 64).
    """
    target.unsqueeze(0).copy_(source.unsqueeze(0))


def _reduce(
    rows: torch.Tensor, scale: torch.Tensor, border: int, levels: int
) -> torch.Tensor:
    r"""Run `levels` levels of parallel cyclic reduction on normalised rows.

    At level $\ell$ with stride $s = 2^\ell$, row $i$ is coupled to the rows
    $i \pm s$. Substituting their equations gives

    $$
    \beta_i = 1 - \hat a_i \hat c_{i-s} - \hat c_i \hat a_{i+s} , \qquad
    \hat a_i' = -\frac{\hat a_i \hat a_{i-s}}{\beta_i} , \qquad
    \hat c_i' = -\frac{\hat c_i \hat c_{i+s}}{\beta_i} , \qquad
    \hat d_i' = \frac{\hat d_i - \hat a_i \hat d_{i-s}
    - \hat c_i \hat d_{i+s}}{\beta_i} ,
    $$

    which couples row $i$ to the rows $i \pm 2s$. A level reads one buffer
    and writes the other, and the neighbours at distance $s$ are slices of
    the buffer that is read, so a level allocates nothing. It takes eight
    tensor operations whatever the size of the batch.

    Args:
        rows: Normalised rows of shape `(3, extent, *batch)` with at least
            `border` zero rows on both sides of the system. Overwritten
            when `levels > 1`.
        scale: Tensor of shape `(n, *batch)`, overwritten.
        border: Position of row 0, at least the largest stride.
        levels: Number of levels.

    Returns:
        The buffer that holds the reduced rows, of the shape of `rows`.
    """
    if levels == 0:
        return rows
    source, target = rows, torch.zeros_like(rows)
    size = scale.shape[0]
    centre = slice(border, border + size)
    for level in range(levels):
        stride = 1 << level
        here, new = source[:, centre], target[:, centre]
        before = source[:, border - stride : border - stride + size]
        after = source[:, border + stride : border + stride + size]
        # `new` first holds the three products with the row before, and
        # `scale` becomes -1 / beta.
        torch.mul(before, here[_LOWER], out=new)
        new[_RHS].addcmul_(here[_UPPER], after[_RHS]).sub_(here[_RHS])
        new[_UPPER].addcmul_(here[_UPPER], after[_LOWER])
        torch.sub(new[_UPPER], 1.0, out=scale).reciprocal_()
        torch.mul(after[_UPPER], here[_UPPER], out=new[_UPPER])
        new.mul_(scale)
        source, target = target, source
    return source


def _thomas(table: torch.Tensor) -> torch.Tensor:
    r"""Solve normalised systems along dimension 1 with the Thomas algorithm.

    The forward sweep replaces $\hat c_i$ and $\hat d_i$ by

    $$
    c_i^* = \frac{\hat c_i}{1 - \hat a_i c_{i-1}^*} , \qquad
    d_i^* = \frac{\hat d_i - \hat a_i d_{i-1}^*}{1 - \hat a_i c_{i-1}^*} ,
    $$

    and the backward sweep replaces $d_i^*$ by $x_i = d_i^* - c_i^* x_{i+1}$.
    Both sweeps work in place, with three and one tensor operations per
    row.

    Args:
        table: Normalised rows of shape `(3, rows, *batch)`, overwritten.

    Returns:
        The solution, a view of `table` of shape `(rows, *batch)`.
    """
    lowers = table[_LOWER].unbind(0)
    uppers = table[_UPPER].unbind(0)
    solution = table[_RHS].unbind(0)
    tails = table[_UPPER:].unbind(1)
    one = table.new_ones(())
    pivot = table.new_empty(table.shape[2:])
    for row in range(1, len(lowers)):
        torch.addcmul(one, lowers[row], uppers[row - 1], value=-1.0, out=pivot)
        solution[row].addcmul_(lowers[row], solution[row - 1], value=-1.0)
        tails[row].div_(pivot)
    for row in range(len(lowers) - 2, -1, -1):
        solution[row].addcmul_(uppers[row], solution[row + 1], value=-1.0)
    return table[_RHS]


def _layout(size: int, levels: int) -> tuple[int, int, int]:
    """Return the position of row 0, the padded size and the rows of a buffer.

    After `levels` reduction levels each system has split into `2**levels`
    interleaved subsystems. Their rows are consecutive once the system is
    padded with identity rows to a multiple of that number, and the zero
    rows after the system are such rows. Full reduction needs no padding.
    """
    group = 1 << levels
    border = group >> 1
    reduced = levels == (size - 1).bit_length()
    padded = size if reduced else -(-size // group) * group
    return border, padded, border + max(size + border, padded)


def _working_elements(size: int, levels: int) -> int:
    """Return the numbers a solve allocates per system, the result included.

    One buffer of three arrays without reduction, two with it, and the
    result, which doubles as scratch space.
    """
    buffers = 2 if levels else 1
    return 3 * _layout(size, levels)[2] * buffers + size


def _solve(
    lower: torch.Tensor,
    diagonal: torch.Tensor,
    upper: torch.Tensor,
    rhs: torch.Tensor,
    levels: int | None = None,
) -> torch.Tensor:
    """Solve validated systems, choosing the number of levels if not given.

    The working memory is one buffer of three numbers per row without
    reduction and two such buffers with it, each widened by about
    `2 ** levels` rows, plus one array of the size of the solution.
    """
    batch = torch.broadcast_shapes(
        *(tensor.shape[:-1] for tensor in (lower, diagonal, upper, rhs))
    )
    size = diagonal.shape[-1]
    if size == 0:
        return diagonal.new_empty((*batch, 0))
    if levels is None:
        levels = _reduction_levels(size, math.prod(batch), diagonal.device)
    group = 1 << levels
    border, padded, extent = _layout(size, levels)
    reduced = levels == (size - 1).bit_length()
    rows = diagonal.new_zeros((3, extent, *batch))
    # The memory of the result serves as scratch space until the solution
    # is written to it.
    result = diagonal.new_empty((*batch, size))
    scratch = result.view(size, *batch)
    _normalized_rows(lower, diagonal, upper, rhs, rows, scratch, border)
    rows = _reduce(rows, scratch, border, levels)
    if reduced:
        solution = rows[_RHS, border : border + size]
    else:
        table = rows[:, border : border + padded].unflatten(1, (-1, group))
        solution = _thomas(table).flatten(0, 1)[:size]
    _reorder(result, solution.movedim(0, -1))
    return result


class _TridiagonalSolve(torch.autograd.Function):
    r"""Tridiagonal solve whose backward pass is one adjoint solve.

    For $A x = d$ and an upstream gradient $g = \partial L / \partial x$, the
    adjoint $\lambda = A^{-\top} g$ gives $\partial L / \partial d = \lambda$
    and $\partial L / \partial A = -\lambda x^\top$, restricted to the three
    diagonals. In forward mode, tangents $\dot A$ and $\dot d$ of the inputs
    give the tangent $\dot x = A^{-1} (\dot d - \dot A x)$ of the solution,
    which is one more solve with the same matrix.

    The solve is batched over leading dimensions, so its `torch.func.vmap`
    rule only moves the mapped dimension to the front. `forward` therefore
    always runs on plain tensors, and may work in place.
    """

    @staticmethod
    def forward(
        lower: torch.Tensor,
        diagonal: torch.Tensor,
        upper: torch.Tensor,
        rhs: torch.Tensor,
    ) -> torch.Tensor:
        return _solve(lower, diagonal, upper, rhs)

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> None:
        lower, diagonal, upper, _ = inputs
        ctx.save_for_backward(lower, diagonal, upper, output)
        ctx.save_for_forward(lower, diagonal, upper, output)
        # A missing gradient or tangent arrives as `None` and costs nothing,
        # instead of as a tensor of zeros.
        ctx.set_materialize_grads(False)
        ctx.shapes = tuple(tensor.shape for tensor in inputs)

    @staticmethod
    def backward(
        ctx: Any, grad_solution: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, ...]:
        if grad_solution is None:
            return None, None, None, None
        lower, diagonal, upper, solution = ctx.saved_tensors
        transposed_lower, transposed_upper = _transposed(lower, upper)
        adjoint = cast(
            torch.Tensor,
            _TridiagonalSolve.apply(
                transposed_lower, diagonal, transposed_upper, grad_solution
            ),
        )
        negative = -adjoint
        neighbours = F.pad(solution, (1, 1))
        grads = (
            negative * neighbours[..., :-2],
            negative * solution,
            negative * neighbours[..., 2:],
            adjoint,
        )
        return tuple(
            grad.sum_to_size(shape) if needed else None
            for grad, shape, needed in zip(
                grads, ctx.shapes, ctx.needs_input_grad, strict=True
            )
        )

    @staticmethod
    def jvp(
        ctx: Any,
        lower_tangent: torch.Tensor | None,
        diagonal_tangent: torch.Tensor | None,
        upper_tangent: torch.Tensor | None,
        rhs_tangent: torch.Tensor | None,
    ) -> torch.Tensor | None:
        lower, diagonal, upper, solution = ctx.saved_tensors
        neighbours = F.pad(solution, (1, 1))
        residual = rhs_tangent
        for tangent, values in (
            (lower_tangent, neighbours[..., :-2]),
            (diagonal_tangent, solution),
            (upper_tangent, neighbours[..., 2:]),
        ):
            if tangent is not None:
                product = tangent * values
                residual = -product if residual is None else residual - product
        if residual is None:
            return None
        tangent = _TridiagonalSolve.apply(lower, diagonal, upper, residual)
        return cast(torch.Tensor, tangent).expand_as(solution)

    @staticmethod
    def vmap(
        info: Any, in_dims: tuple[int | None, ...], *inputs: torch.Tensor
    ) -> tuple[torch.Tensor, int]:
        """Map the solve over one more leading dimension.

        Each mapped input gets its mapped dimension first, followed by
        dimensions of size one up to the largest number of batch dimensions
        of an example, so that the inputs broadcast as they do without
        `vmap`. The solve is called again through `apply`, which handles a
        further level of `vmap` or of differentiation.
        """
        rank = max(
            tensor.dim() - (dim is not None)
            for tensor, dim in zip(inputs, in_dims, strict=True)
        )
        aligned = []
        for tensor, dim in zip(inputs, in_dims, strict=True):
            if dim is not None:
                tensor = tensor.movedim(dim, 0)
                example = tensor.shape[1:]
                tensor = tensor.reshape(
                    info.batch_size, *(1,) * (rank - len(example)), *example
                )
            aligned.append(tensor)
        return cast(torch.Tensor, _TridiagonalSolve.apply(*aligned)), 0
