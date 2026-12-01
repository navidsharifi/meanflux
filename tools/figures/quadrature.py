r"""Data of the quadrature figure.

The figure reads a Gaussian density on a coarse grid as constant on each
cell and moves a threshold $a$ across it. For every threshold it shows the
part of each cell below $a$, the probability $\mathrm{LPM}_0(a) = P(X \le a)$
and the expected shortfall $\mathrm{LPM}_1(a) = E[(a - X)^+]$, both computed
by `lower_partial_moment` in one batched call, next to the closed forms of
the Gaussian law, $\Phi(z)$ and $(a - \mu) \Phi(z) + \sigma \varphi(z)$ with
$z = (a - \mu) / \sigma$.
"""

import math
from typing import Any

import torch

from meanflux import Grid
from meanflux.numerics import lower_partial_moment, midpoint

__all__ = ["figure", "gaussian_moment"]

# A coarse grid, so that the cells are visible, and thresholds every 0.05
# from the outer face of the first cell to that of the last. The faces lie
# on that lattice, so the kinks of order 0 are sampled exactly.
_LOWER, _UPPER, _SIZE = -3.0, 3.0, 13
_MEAN, _DEVIATION = 0.6, 1.0
_THRESHOLD_STEP = 0.05
_DIGITS = 5


def gaussian_moment(threshold: float, order: int) -> float:
    r"""Return the lower partial moment of order 0 or 1 of the Gaussian law.

    Args:
        threshold: Threshold $a$.
        order: 0 or 1.

    Returns:
        $\Phi(z)$ for order 0 and $(a - \mu) \Phi(z) + \sigma \varphi(z)$ for
        order 1.
    """
    z = (threshold - _MEAN) / _DEVIATION
    cdf = 0.5 * math.erfc(-z / math.sqrt(2.0))
    if order == 0:
        return cdf
    pdf = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return (threshold - _MEAN) * cdf + _DEVIATION * pdf


def figure() -> dict[str, Any]:
    """Return the data of the quadrature figure.

    Returns:
        The grid, the cell values of the density (normalised to unit mass by
        `midpoint`), the thresholds, and the two moments of the cells and of
        the Gaussian law at every threshold.
    """
    grid = Grid(lower=_LOWER, upper=_UPPER, size=_SIZE)
    points = grid.points(dtype=torch.float64)
    density = torch.exp(-0.5 * ((points - _MEAN) / _DEVIATION) ** 2)
    density = density / midpoint(density, spacing=grid.spacing)
    half = 0.5 * grid.spacing
    count = round((_UPPER - _LOWER + 2.0 * half) / _THRESHOLD_STEP) + 1
    thresholds = torch.linspace(
        _LOWER - half, _UPPER + half, count, dtype=torch.float64
    )
    values = thresholds.tolist()

    def rounded(tensor: torch.Tensor) -> list[float]:
        return [round(value, _DIGITS) for value in tensor.tolist()]

    return {
        "lower": _LOWER,
        "upper": _UPPER,
        "size": _SIZE,
        "spacing": grid.spacing,
        "mean": _MEAN,
        "deviation": _DEVIATION,
        "density": rounded(density),
        "thresholds": {"lower": values[0], "upper": values[-1], "size": count},
        "probability": rounded(lower_partial_moment(density, thresholds, grid=grid)),
        "shortfall": rounded(
            lower_partial_moment(density, thresholds, grid=grid, order=1)
        ),
        "gaussian_probability": [
            round(gaussian_moment(value, 0), _DIGITS) for value in values
        ],
        "gaussian_shortfall": [
            round(gaussian_moment(value, 1), _DIGITS) for value in values
        ],
    }
