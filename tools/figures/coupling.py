r"""Data of the coupling figure.

The figure shows the Gaussian equilibrium of the mean-target
linear-quadratic game, `meanflux.LinearQuadraticHamiltonian` with
`meanflux.MeanTargetCouplingCost`, for several weights $\theta$ of the
mean in the target. It is the closed form of `tests.oracles`, the
reference the solvers are tested against, and needs no solver. For each
$\theta$ it records the mean and the standard deviation of the inventory
over time, and the stationary mean
$h \bar x / (h + \kappa (1 - \theta))$ that the mean approaches away from
the horizon.
"""

import math
from typing import Any

from tests.oracles import linear_quadratic_equilibrium

__all__ = ["figure", "run"]

_GAME: dict[str, Any] = {
    "ordering_cost": 1.0,
    "deviation_cost": 1.0,
    "target": 2.0,
    "coupling_deviation_cost": 2.0,
    "demand": 0.5,
    "volatility": 0.6,
    "initial_mean": 0.0,
    "initial_variance": 0.49,
}
_HORIZON = 4.0
_STEPS = 80
_MEAN_WEIGHTS = (-1.0, 0.0, 0.5, 1.0)
_DIGITS = 4


def run(mean_weight: float) -> dict[str, Any]:
    r"""Return the mean and the deviation of the equilibrium for one $\theta$.

    Args:
        mean_weight: Weight $\theta$ of the mean in the target.

    Returns:
        $\theta$, the mean and the standard deviation at every time point,
        the stationary mean, and whether the coupling is monotone.
    """
    solution = linear_quadratic_equilibrium(
        horizon=_HORIZON, steps=_STEPS, mean_weight=mean_weight, **_GAME
    )
    h, kappa = _GAME["deviation_cost"], _GAME["coupling_deviation_cost"]
    return {
        "mean_weight": mean_weight,
        "mean": [round(value, _DIGITS) for value in solution.mean.tolist()],
        "deviation": [
            round(math.sqrt(value), _DIGITS) for value in solution.variance.tolist()
        ],
        "stationary_mean": round(
            h * _GAME["target"] / (h + kappa * (1.0 - mean_weight)), _DIGITS
        ),
        "monotone": kappa * mean_weight <= 0.0,
    }


def figure() -> dict[str, Any]:
    """Return the data of the coupling figure.

    Returns:
        The time points, the coefficients of the game, and one run per
        weight of the mean.
    """
    return {
        "times": [
            round(_HORIZON * step / _STEPS, _DIGITS) for step in range(_STEPS + 1)
        ],
        "game": dict(_GAME),
        "runs": [run(mean_weight) for mean_weight in _MEAN_WEIGHTS],
    }
