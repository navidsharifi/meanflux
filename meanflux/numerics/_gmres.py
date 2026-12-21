r"""Generalised minimal residual method for a batch of matrix-free systems.

GMRES (Saad and Schultz, 1986) solves $A x = b$ for a nonsingular matrix
that is known only through its product with a vector. From the start
$x_0 = 0$, the Arnoldi process builds an orthonormal basis
$V_k = (v_1, \dots, v_k)$ of the Krylov space
$\operatorname{span}\{b, A b, \dots, A^{k-1} b\}$ with $v_1 = b / \beta$ and
$\beta = \lVert b \rVert$, and the relation
$A V_k = V_{k+1} \bar H_k$ with an upper Hessenberg matrix $\bar H_k$ of
$k + 1$ rows and $k$ columns. The iterate is the vector of the space with
the smallest residual,

$$
x_k = V_k \, y_k , \qquad
y_k = \arg\min_y \, \lVert \beta e_1 - \bar H_k \, y \rVert ,
$$

so the residual never grows with $k$.

`gmres` is written for the equilibrium solvers, which call it inside an
iteration that must not read the device on the host. It runs the same
number of iterations for every system of the batch, without a restart and
without a test of the residual, and solves the small least-squares problem
once at the end through its normal equations, which is the batched method
of `jax.scipy.sparse.linalg.gmres`. The normal equations square the
condition number of $\bar H_k$, which the inexact steps of a Newton
iteration tolerate, and they need one dense solve of size $k$ for the
whole batch. A new vector is orthogonalised
against the basis by the classical Gram-Schmidt process applied twice, two
matrix products per pass, which keeps the basis orthogonal to rounding
(Giraud et al., 2005).

When the Krylov space of a system stops growing, the new vector is zero up
to rounding and the iterate is the exact solution. Such a system is
detected when the norm of the orthogonalised vector falls below the
machine epsilon times its norm before, as SciPy and JAX do. Its basis is
then padded with zero vectors and its Hessenberg matrix with columns of the
identity, so the least-squares problem keeps full rank and the later
iterations change nothing. A right-hand side of zero is the same case from
the first vector on, and its solution is zero.

Each call holds the basis of $k + 1$ vectors and, while a vector is added,
a second copy of it.

References:
    L. Giraud, J. Langou, M. Rozloznik and J. van den Eshof (2005). Rounding
    error analysis of the classical Gram-Schmidt orthogonalization process.
    *Numerische Mathematik*, 101, 87-100.

    Y. Saad and M. H. Schultz (1986). GMRES: a generalized minimal residual
    algorithm for solving nonsymmetric linear systems. *SIAM Journal on
    Scientific and Statistical Computing*, 7(3), 856-869.
"""

from collections.abc import Callable

import torch
import torch.nn.functional as F

from meanflux.core._validation import validate_count

__all__ = ["gmres"]


def gmres(
    operator: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    *,
    iterations: int,
) -> torch.Tensor:
    r"""Return the GMRES iterate of $A x = b$ after `iterations` steps from zero.

    The routine is differentiable through every step, never synchronises
    the device with the host, and computes in the dtype of `rhs`.

    Args:
        operator: Product $v \mapsto A v$, which maps a tensor of shape
            `(*batch, n)` to one of the same shape, one system per batch
            element.
        rhs: Right-hand sides $b$, shape `(*batch, n)`.
        iterations: Number of iterations $k$, at least 1. The iterate is
            exact when $k$ reaches the dimension of the Krylov space.

    Returns:
        The iterates $x_k$, shape `(*batch, n)`.

    Raises:
        TypeError: If `iterations` is not a Python integer.
        ValueError: If `iterations < 1`.
    """
    validate_count(iterations, "iterations", minimum=1)
    epsilon = torch.finfo(rhs.dtype).eps
    squared = rhs.square().sum(dim=-1, keepdim=True)
    growing = squared > 0.0
    scale = torch.sqrt(torch.where(growing, squared, 1.0))
    basis = torch.where(growing, rhs / scale, 0.0).unsqueeze(-2)
    columns = []
    for index in range(iterations):
        product = operator(basis[..., index, :])
        before = product.square().sum(dim=-1, keepdim=True)
        first = basis @ product.unsqueeze(-1)
        product = product - (basis.mT @ first).squeeze(-1)
        second = basis @ product.unsqueeze(-1)
        product = product - (basis.mT @ second).squeeze(-1)
        after = product.square().sum(dim=-1, keepdim=True)
        extends = growing & (after > epsilon * epsilon * before)
        norm = torch.sqrt(torch.where(extends, after, 1.0))
        # Below the diagonal: the norm while the space grows, zero when it
        # stops, and one afterwards, which keeps the columns independent.
        below = torch.where(growing, torch.where(extends, norm, 0.0), 1.0)
        column = torch.cat([(first + second).squeeze(-1), below], dim=-1)
        columns.append(F.pad(column, (0, iterations - index - 1)))
        unit = torch.where(extends, product / norm, 0.0)
        basis = torch.cat([basis, unit.unsqueeze(-2)], dim=-2)
        growing = extends
    hessenberg = torch.stack(columns, dim=-1)
    target = (scale * hessenberg[..., 0, :]).unsqueeze(-1)
    weights = torch.linalg.solve_ex(hessenberg.mT @ hessenberg, target).result
    solution: torch.Tensor = (basis[..., :-1, :].mT @ weights).squeeze(-1)
    return solution
