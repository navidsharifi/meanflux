r"""Data of the upwind-operator figure.

The figure follows a density under the Fokker-Planck equation of an
Ornstein-Uhlenbeck process, $dX_t = \theta (\mu - X_t) \, dt + \sigma \, dW_t$,
from a narrow Gaussian to the stationary one. Each time step is the implicit
step $(I - \Delta t \, A^\top) m^{k+1} = m^k$ with the generator $A$ of
`upwind_generator` and the solver `solve_tridiagonal`. The exact density is
Gaussian at every time, with

$$
\mathbb{E}[X_t] = \mu + (x_0 - \mu) e^{-\theta t} , \qquad
\operatorname{Var}[X_t] = v_0 e^{-2 \theta t}
+ \frac{\nu}{\theta} \left(1 - e^{-2 \theta t}\right) ,
$$

so the figure shows the error of the scheme on three grids, next to its
mass and its smallest value.
"""

import math
from typing import Any

import torch
import torch.nn.functional as F

from meanflux import Grid
from meanflux.numerics import solve_tridiagonal, upwind_generator

__all__ = ["evolve", "figure", "moments"]

# Ornstein-Uhlenbeck drift theta (mu - x) and diffusion coefficient nu, a
# narrow initial Gaussian far from the mean, and a domain wide enough that
# the truncated tails carry less than 1e-9 of the mass.
_LOWER, _UPPER = -4.0, 4.0
_RATE, _MEAN, _DIFFUSION = 1.0, 1.0, 0.5
_START_MEAN, _START_VARIANCE = -2.0, 0.1
_HORIZON, _STEPS, _FRAMES = 3.0, 300, 20
_SIZES = (41, 81, 161)
_DIGITS = 3


def moments(time: float) -> tuple[float, float]:
    r"""Return the mean and the variance of the exact density at `time`.

    Args:
        time: Time $t \ge 0$.

    Returns:
        The pair `(mean, variance)`.
    """
    decay = math.exp(-_RATE * time)
    mean = _MEAN + (_START_MEAN - _MEAN) * decay
    stationary = _DIFFUSION / _RATE
    variance = _START_VARIANCE * decay**2 + stationary * (1.0 - decay**2)
    return mean, variance


def _gaussian(points: torch.Tensor, mean: float, variance: float) -> torch.Tensor:
    """Return the Gaussian density with the given moments at `points`."""
    return torch.exp(-((points - mean) ** 2) / (2.0 * variance)) / math.sqrt(
        2.0 * math.pi * variance
    )


def evolve(size: int) -> dict[str, Any]:
    r"""Run the implicit upwind scheme on a grid of `size` points.

    Args:
        size: Number of grid points.

    Returns:
        The grid size and spacing, the density at every frame rounded to
        three decimals, the largest deviation of the mass $h \sum_i m_i$ from
        one over all time steps, the smallest density over all time steps,
        and the largest pointwise error against the exact density at every
        frame.
    """
    grid = Grid(lower=_LOWER, upper=_UPPER, size=size)
    spacing = grid.spacing
    points = grid.points(dtype=torch.float64)
    drift = _RATE * (_MEAN - points)
    lower, diagonal, upper = upwind_generator(
        torch.where(drift > 0, drift, 0.0),
        torch.where(drift < 0, -drift, 0.0),
        torch.tensor([_DIFFUSION], dtype=torch.float64),
        spacing=spacing,
    )
    # The Fokker-Planck operator is the transpose of the generator.
    step = _HORIZON / _STEPS
    matrix = (
        -step * F.pad(upper, (1, 0))[:-1],
        1.0 - step * diagonal,
        -step * F.pad(lower, (0, 1))[1:],
    )
    density = _gaussian(points, _START_MEAN, _START_VARIANCE)
    density = density / (spacing * density.sum())
    every = _STEPS // _FRAMES
    frames, errors = [density], []
    masses, minima = [spacing * density.sum()], [density.min()]
    for index in range(1, _STEPS + 1):
        density = solve_tridiagonal(*matrix, density)
        masses.append(spacing * density.sum())
        minima.append(density.min())
        if index % every == 0:
            frames.append(density)
    for frame, values in enumerate(frames):
        exact = _gaussian(points, *moments(frame * every * step))
        errors.append(float((values - exact).abs().max()))
    return {
        "size": size,
        "spacing": spacing,
        "density": [
            [round(value, _DIGITS) for value in values.tolist()] for values in frames
        ],
        "mass_drift": float((torch.stack(masses) - 1.0).abs().max()),
        "minimum": float(torch.stack(minima).min()),
        "error": errors,
    }


def figure() -> dict[str, Any]:
    """Return the data of the upwind-operator figure.

    Returns:
        The domain, the coefficients of the process, the frame times with
        the moments of the exact density, and the run of the scheme on each
        grid.
    """
    step = _HORIZON / _STEPS
    every = _STEPS // _FRAMES
    times = [frame * every * step for frame in range(_FRAMES + 1)]
    return {
        "lower": _LOWER,
        "upper": _UPPER,
        "rate": _RATE,
        "mean": _MEAN,
        "diffusion": _DIFFUSION,
        "step": step,
        "times": times,
        "moments": [list(moments(time)) for time in times],
        "grids": [evolve(size) for size in _SIZES],
    }
