r"""Backtracking line search of the Newton solvers.

A Newton step $z + t \, \delta z$ on the equations $R(z) = 0$ is shortened
until it lowers the merit function $\phi(z) = \tfrac{1}{2} \lVert R(z)
\rVert^2$ enough. Along the Newton direction the slope of $\phi$ at $t = 0$
is $-2 \phi(z)$, so the Armijo condition reads

$$
\phi(z + t \, \delta z) \le (1 - 2 c \, t) \, \phi(z) ,
$$

with $c = 10^{-4}$ (Nocedal and Wright, 2006, Section 11.2). The solvers
try the step lengths $1, 1/2, 1/4, \dots$ all at once, along a leading
dimension, so the search has no Python branch on tensor values.

References:
    J. Nocedal and S. J. Wright (2006). *Numerical Optimization*, 2nd
    edition. Springer.
"""

import torch

__all__ = ["armijo_index"]

# Sufficient decrease of the Armijo condition (Nocedal and Wright, 2006).
_ARMIJO = 1e-4


def armijo_index(
    merit: torch.Tensor, merits: torch.Tensor, lengths: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the index of the step length that the line search takes.

    The largest step length that satisfies the Armijo condition is taken.
    When none does, the step with the smallest merit is, even if it raises
    the merit, since a step that never moves would stall at a kink of the
    Hamiltonian, where the Newton direction need not be one of descent. A
    merit of `nan` is never chosen over a finite one.

    Args:
        merit: Merit at the iterate, shape `(*shape,)`.
        merits: Merit at each candidate, shape `(S, *shape)`.
        lengths: Step lengths in decreasing order, with `S` entries in any
            shape.

    Returns:
        The index of the chosen candidate, int64, and whether it satisfies
        the Armijo condition, both of shape `(*shape,)`.
    """
    steps = lengths.reshape(-1, *(1,) * merit.dim())
    accepted = merits <= (1.0 - 2.0 * _ARMIJO * steps) * merit
    lowest = torch.nan_to_num(merits, nan=torch.inf).argmin(dim=0)
    found = accepted.any(dim=0)
    return torch.where(found, accepted.to(torch.int8).argmax(dim=0), lowest), found
