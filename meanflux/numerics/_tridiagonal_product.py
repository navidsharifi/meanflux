r"""Product of the transpose of a tridiagonal matrix with a vector.

The Fokker-Planck equations of the scheme apply the transpose $A^\top$ of
the upwind generator to a density, in the residual of the finite-horizon
system and in the equations of the ergodic one. Both solvers take the
product from here.
"""

import torch
import torch.nn.functional as F

__all__ = ["transposed_product"]


def transposed_product(
    lower: torch.Tensor,
    diagonal: torch.Tensor,
    upper: torch.Tensor,
    vector: torch.Tensor,
) -> torch.Tensor:
    r"""Return $A^\top v$ for the tridiagonal $A$ with the given diagonals.

    `upper[..., i]` couples row $i$ to $i + 1$ and `lower[..., i]` row $i$
    to $i - 1$, as in `meanflux.numerics.upwind_generator`. Entry $j$ of
    $A^\top v$ gathers what rows $j - 1$ and $j + 1$ send to $j$.
    """
    rising = F.pad((upper * vector)[..., :-1], (1, 0))
    falling = F.pad((lower * vector)[..., 1:], (0, 1))
    return diagonal * vector + rising + falling
