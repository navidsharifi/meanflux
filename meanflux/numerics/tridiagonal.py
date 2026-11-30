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
On a GPU the target is 1024 systems per streaming multiprocessor, and on a
CPU 256 per thread. Both values were measured on the MeanFlux benchmark
workload. The number of levels depends only on shapes and on the device,
so the solve never synchronises the device with the host. Results for
different batch sizes can differ in the last bits, because the number of
levels differs.

Neither phase pivots. Both are stable when the matrix is diagonally
dominant by rows (Higham, 2002, Section 9.5), and every reduction level
preserves that property (Heller, 1976). The monotone schemes in MeanFlux
produce such matrices.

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

from functools import cache
from typing import Any, cast

import torch
import torch.nn.functional as F

from meanflux.core.precision import working_dtype

__all__ = ["solve_tridiagonal"]

_SYSTEMS_PER_MULTIPROCESSOR = 1024
_SYSTEMS_PER_CPU_THREAD = 256


def solve_tridiagonal(
    lower: torch.Tensor,
    diagonal: torch.Tensor,
    upper: torch.Tensor,
    rhs: torch.Tensor,
) -> torch.Tensor:
    r"""Solve a batch of tridiagonal linear systems.

    The four inputs broadcast against each other over their leading
    dimensions, so one matrix can be shared by many right-hand sides and the
    other way round. The solve is differentiable with respect to all four
    inputs. Its backward pass costs one more tridiagonal solve, with the
    transposed matrix, and does not store intermediate results. The solve
    never synchronises the device with the host. Half-precision inputs are
    solved in float32 and the solution is rounded back, see
    `meanflux.core.working_dtype`.

    Args:
        lower: Sub-diagonal $a$, shape `(*batch, n)`. Entry `lower[..., i]`
            multiplies `x[..., i - 1]`, and `lower[..., 0]` is ignored.
        diagonal: Diagonal $b$, shape `(*batch, n)`.
        upper: Super-diagonal $c$, shape `(*batch, n)`. Entry `upper[..., i]`
            multiplies `x[..., i + 1]`, and `upper[..., -1]` is ignored.
        rhs: Right-hand side $d$, shape `(*batch, n)`.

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
    dtype = working_dtype(diagonal)
    solution = _TridiagonalSolve.apply(
        lower.to(dtype), diagonal.to(dtype), upper.to(dtype), rhs.to(dtype)
    )
    return cast(torch.Tensor, solution).to(diagonal.dtype)


def _validate(*tensors: torch.Tensor) -> None:
    """Check dtypes, devices and shapes, using tensor metadata only."""
    dtype, device = tensors[0].dtype, tensors[0].device
    if not dtype.is_floating_point:
        raise TypeError(f"Expected real floating-point tensors, got {dtype}.")
    if any(tensor.dtype != dtype for tensor in tensors):
        dtypes = sorted({str(tensor.dtype) for tensor in tensors})
        raise TypeError(f"Expected one dtype for all inputs, got {dtypes}.")
    if any(tensor.device != device for tensor in tensors):
        devices = sorted({str(tensor.device) for tensor in tensors})
        raise ValueError(f"Expected one device for all inputs, got {devices}.")
    if any(tensor.dim() == 0 for tensor in tensors):
        raise ValueError("Expected tensors of shape (*batch, n), got a scalar.")
    sizes = {tensor.shape[-1] for tensor in tensors}
    if len(sizes) != 1:
        raise ValueError(f"Expected one system size n, got sizes {sorted(sizes)}.")
    try:
        torch.broadcast_shapes(*(tensor.shape[:-1] for tensor in tensors))
    except RuntimeError as error:
        raise ValueError(f"Batch shapes do not broadcast: {error}") from error


@cache
def _target_systems(device_type: str, device_index: int | None) -> int:
    """Return the number of independent systems that occupies a device."""
    if device_type == "cuda":
        properties = torch.cuda.get_device_properties(device_index)
        return _SYSTEMS_PER_MULTIPROCESSOR * properties.multi_processor_count
    return _SYSTEMS_PER_CPU_THREAD * torch.get_num_threads()


def _reduction_levels(size: int, systems: int, device: torch.device) -> int:
    """Return the number of reduction levels before the Thomas phase."""
    full = (size - 1).bit_length()
    target = _target_systems(device.type, device.index)
    needed = (-(-target // max(systems, 1)) - 1).bit_length()
    return min(full, needed)


def _reduce(
    lower: torch.Tensor,
    diagonal: torch.Tensor,
    upper: torch.Tensor,
    rhs: torch.Tensor,
    levels: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Run `levels` levels of parallel cyclic reduction.

    At level $\ell$ with stride $s = 2^\ell$, row $i$ subtracts multiples of
    rows $i - s$ and $i + s$ to eliminate its couplings to them. Rows near
    the ends have no such neighbour, and their couplings to it are already
    zero, so those updates are computed on slices and padded with zeros.
    The updates are out of place, so that `torch.func.vmap` can map over any
    subset of the inputs.
    """
    for level in range(levels):
        stride = 1 << level
        before, after = (stride, 0), (0, stride)
        inverse = diagonal.reciprocal()
        from_prev = lower[..., stride:] * inverse[..., :-stride]
        from_next = upper[..., :-stride] * inverse[..., stride:]
        lower, diagonal, upper, rhs = (
            -F.pad(lower[..., :-stride] * from_prev, before),
            diagonal
            - F.pad(upper[..., :-stride] * from_prev, before)
            - F.pad(lower[..., stride:] * from_next, after),
            -F.pad(upper[..., stride:] * from_next, after),
            rhs
            - F.pad(rhs[..., :-stride] * from_prev, before)
            - F.pad(rhs[..., stride:] * from_next, after),
        )
    return lower, diagonal, upper, rhs


def _thomas(
    lower: torch.Tensor,
    diagonal: torch.Tensor,
    upper: torch.Tensor,
    rhs: torch.Tensor,
) -> torch.Tensor:
    """Solve along dimension 0 with the Thomas algorithm.

    The sequential dimension comes first, so that each step reads one
    contiguous slab of all the independent systems.
    """
    upper_reduced = [upper[0] / diagonal[0]]
    rhs_reduced = [rhs[0] / diagonal[0]]
    for row in range(1, diagonal.shape[0]):
        pivot = diagonal[row] - lower[row] * upper_reduced[-1]
        upper_reduced.append(upper[row] / pivot)
        rhs_reduced.append((rhs[row] - lower[row] * rhs_reduced[-1]) / pivot)
    solution = [rhs_reduced[-1]]
    for row in range(diagonal.shape[0] - 2, -1, -1):
        solution.append(rhs_reduced[row] - upper_reduced[row] * solution[-1])
    return torch.stack(solution[::-1])


def _solve(
    lower: torch.Tensor,
    diagonal: torch.Tensor,
    upper: torch.Tensor,
    rhs: torch.Tensor,
    levels: int | None = None,
) -> torch.Tensor:
    """Solve validated systems, choosing the number of levels if not given."""
    lower, diagonal, upper, rhs = torch.broadcast_tensors(lower, diagonal, upper, rhs)
    size = diagonal.shape[-1]
    if size == 0:
        return rhs / diagonal
    if levels is None:
        levels = _reduction_levels(size, diagonal.numel() // size, diagonal.device)
    lower, diagonal, upper, rhs = _reduce(
        F.pad(lower[..., 1:], (1, 0)),
        diagonal,
        F.pad(upper[..., :-1], (0, 1)),
        rhs,
        levels,
    )
    if levels == (size - 1).bit_length():
        return rhs / diagonal
    # Split each system into its 2**levels interleaved subsystems, padded
    # with identity rows to equal length, with the sequential dimension
    # first. The padding rows are decoupled, because after the reduction no
    # row couples to an index outside the system.
    group = 1 << levels
    padding = (0, -size % group)
    split = [
        F.pad(tensor, padding, value=fill).unflatten(-1, (-1, group)).movedim(-2, 0)
        for tensor, fill in ((lower, 0.0), (diagonal, 1.0), (upper, 0.0), (rhs, 0.0))
    ]
    solution = _thomas(*(tensor.contiguous() for tensor in split))
    return solution.movedim(0, -2).flatten(-2)[..., :size]


class _TridiagonalSolve(torch.autograd.Function):
    r"""Tridiagonal solve whose backward pass is one adjoint solve.

    For $A x = d$ and an upstream gradient $g = \partial L / \partial x$, the
    adjoint $\lambda = A^{-\top} g$ gives $\partial L / \partial d = \lambda$
    and $\partial L / \partial A = -\lambda x^\top$, restricted to the three
    diagonals.
    """

    generate_vmap_rule = True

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
        ctx.shapes = tuple(tensor.shape for tensor in inputs)

    @staticmethod
    def backward(
        ctx: Any, grad_solution: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        lower, diagonal, upper, solution = ctx.saved_tensors
        transposed_lower = F.pad(upper, (1, 0))[..., :-1]
        transposed_upper = F.pad(lower, (0, 1))[..., 1:]
        adjoint = cast(
            torch.Tensor,
            _TridiagonalSolve.apply(
                transposed_lower, diagonal, transposed_upper, grad_solution
            ),
        )
        grads = (
            -adjoint * F.pad(solution, (1, 0))[..., :-1],
            -adjoint * solution,
            -adjoint * F.pad(solution, (0, 1))[..., 1:],
            adjoint,
        )
        return tuple(
            grad.sum_to_size(shape) if needed else None
            for grad, shape, needed in zip(
                grads, ctx.shapes, ctx.needs_input_grad, strict=True
            )
        )
