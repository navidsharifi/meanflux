r"""Data of the time-step figure.

The figure follows Newton's method inside one implicit HJB step of
`meanflux.numerics.hjb_step`. For each step size $\Delta t$ it records the
residual

$$
r_k = \max_i \Big| \frac{u_{k,i} - u^{n+1}_i}{\Delta t} - \nu (\Delta_h u_k)_i
+ g\big((D^+ u_k)_i, (D^- u_k)_i\big) - \bar\ell_i \Big|
$$

of the iterate $u_k$ after $k$ iterations, together with the iterates
themselves. The residual is assembled from the public routines of the
package, and $\nu \Delta_h u = \nu (D^+ u - D^- u) / h$ is the diffusion
part of `upwind_generator` with its reflecting ends. One Fokker-Planck step
from the converged value function records the mass the adjoint step keeps.
"""

from typing import Any

import torch

from meanflux import Grid, OrderRateHamiltonian
from meanflux.numerics import (
    fokker_planck_step,
    hjb_step,
    midpoint,
    one_sided_differences,
)

__all__ = ["figure", "newton_run", "residual"]

_GRID = Grid(lower=-10.0, upper=30.0, size=401)
_STEP_SIZES = (0.01, 0.1, 1.0)
_ITERATIONS = 8
_DEFAULT_ITERATIONS = 4
_DEMAND = 2.0
_DIFFUSION = 0.125
_TARGET = 5.0
_SHOWN = (-10.0, 20.0)
_DIGITS = 5


def _hamiltonian() -> OrderRateHamiltonian:
    return OrderRateHamiltonian(1.0, 0.1, 1.0, dtype=torch.float64)


def _node(value: float) -> torch.Tensor:
    return torch.tensor([value], dtype=torch.float64)


def _terminal_value() -> torch.Tensor:
    points = _GRID.points(dtype=torch.float64)
    return (0.05 * (points - _TARGET).square()).unsqueeze(0)


def residual(value: torch.Tensor, value_next: torch.Tensor, step_size: float) -> float:
    r"""Return the largest residual of the implicit HJB equation at `value`.

    Args:
        value: Iterate $u_k$, shape `(1, n)`.
        value_next: Value function $u^{n+1}$ at the later time, shape `(1, n)`.
        step_size: Time step $\Delta t$.

    Returns:
        The maximum norm of the residual over the grid.
    """
    hamiltonian = _hamiltonian()
    forward, backward = one_sided_differences(value, spacing=_GRID.spacing)
    numerical = hamiltonian.numerical_hamiltonian(forward, backward, _node(_DEMAND))
    diffusion = _DIFFUSION * (forward - backward) / _GRID.spacing
    equation = (
        (value - value_next) / step_size
        - diffusion
        + numerical
        - hamiltonian.running_cost(_GRID)
    )
    return float(equation.abs().max())


def newton_run(step_size: float) -> dict[str, Any]:
    r"""Return the residual and the iterates of Newton's method for one step.

    Args:
        step_size: Time step $\Delta t$.

    Returns:
        The step size, the residual after 0 to `_ITERATIONS` iterations,
        the iterates on the shown part of the grid, and the mass drift of
        one Fokker-Planck step from the converged value function.
    """
    hamiltonian = _hamiltonian()
    value_next = _terminal_value()
    cost = hamiltonian.running_cost(_GRID)
    options: dict[str, Any] = {
        "hamiltonian": hamiltonian,
        "demand": _node(_DEMAND),
        "diffusion": _node(_DIFFUSION),
        "step_size": step_size,
        "spacing": _GRID.spacing,
    }
    iterates = [value_next] + [
        hjb_step(value_next, cost, newton_iterations=count, **options)
        for count in range(1, _ITERATIONS + 1)
    ]
    shown = _shown_mask()
    points = _GRID.points(dtype=torch.float64)
    density = torch.exp(-0.5 * (points + 2.0).square()).unsqueeze(0)
    density = density / midpoint(density, spacing=_GRID.spacing)
    after = fokker_planck_step(density, iterates[-1], **options)
    drift = midpoint(after - density, spacing=_GRID.spacing)
    return {
        "step_size": step_size,
        "residual": [residual(value, value_next, step_size) for value in iterates],
        "iterates": [
            [round(item, _DIGITS) for item in value[0, shown].tolist()]
            for value in iterates
        ],
        "mass_drift": abs(float(drift)),
    }


def _shown_mask() -> torch.Tensor:
    points = _GRID.points(dtype=torch.float64)
    return (points >= _SHOWN[0]) & (points <= _SHOWN[1])


def figure() -> dict[str, Any]:
    """Return the data of the time-step figure.

    Returns:
        The grid points shown, the default number of iterations, the
        rounding level of float64, and one Newton run per step size.
    """
    points = _GRID.points(dtype=torch.float64)[_shown_mask()]
    return {
        "points": [round(value, _DIGITS) for value in points.tolist()],
        "default_iterations": _DEFAULT_ITERATIONS,
        "epsilon": torch.finfo(torch.float64).eps,
        "runs": [newton_run(step_size) for step_size in _STEP_SIZES],
    }
