r"""Report of a density that the grid truncates.

Both ends of a grid reflect, so a density whose tail the grid cuts keeps
its mass at an end instead of losing it. The discrete system is still
solved and the mass is still one, so neither the residual nor the mass
shows it. The density at an end relative to its largest value on the grid
does: it is 1 when the mass piles up at the end and many orders of
magnitude smaller when the density decays inside the grid, and it does not
depend on the grid spacing, unlike the mass $h \, m_0$ of the end cell.

The results compute the ratio with `relative_boundary_density`, and a
solver with `validate` warns through `warn_if_truncated`, so the bound and
the message have one copy.
"""

import warnings

import torch

from meanflux.core.grid import Grid

__all__ = ["relative_boundary_density", "warn_if_truncated"]

# Largest density at an end of the grid, relative to the peak, that
# `validate` accepts. On the named games a density that decays inside the
# grid gives 4e-6 at most in the stationary system, and one that piles up at
# an end gives 1 (D230).
_BOUNDARY_RATIO = 1e-3


def relative_boundary_density(density: torch.Tensor) -> torch.Tensor:
    r"""Return the density at both ends of the grid relative to its largest value.

    Args:
        density: Density on the grid, shape `(..., Nx)`.

    Returns:
        $m_0 / \max_i m_i$ and $m_{N_x - 1} / \max_i m_i$ along a new last
        dimension, shape `(..., 2)`, in the dtype of the density.
    """
    ends = density[..., [0, -1]]
    return ends / density.amax(dim=-1, keepdim=True)


def warn_if_truncated(
    ratios: torch.Tensor, grid: Grid, *, density: str, result: str
) -> None:
    """Warn when a density reaches an end of the grid.

    One host read, of the largest ratio at each end over every other
    dimension. Written as `not ratio <= bound`, so that `nan` warns too.

    Args:
        ratios: Output of `relative_boundary_density`, shape `(..., 2)`.
        grid: Grid of the density.
        density: Words for the density in the message, such as
            `"stationary density"`.
        result: Name of the result class whose method returns `ratios`.

    Warns:
        UserWarning: Once per end of the grid at which a ratio is above
            `1e-3` or is `nan`.
    """
    largest = ratios.flatten(end_dim=-2).amax(dim=0)
    for end, ratio in zip(("lower", "upper"), largest.tolist(), strict=True):
        if not ratio <= _BOUNDARY_RATIO:
            warnings.warn(
                f"The {density} reaches {100 * ratio:.3g}% of its largest "
                f"value at the {end} end of the grid [{grid.lower}, "
                f"{grid.upper}], so the grid truncates it. Widen the grid "
                f"until {result}.relative_boundary_density() is small.",
                UserWarning,
                stacklevel=2,
            )
