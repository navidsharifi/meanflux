r"""Data of the Hamiltonian figure.

The figure shows the Engquist-Osher splitting of `OrderRateHamiltonian`
for several fill factors and demands. With $g$ the numerical Hamiltonian,
$g(p, 0)$ is the nonincreasing part $H_\downarrow(p)$ and $g(0, p)$ the
nondecreasing part, both up to a constant, and they add up to $H_0(p)$.
Below, the drifts $b^\uparrow$ and $b^\downarrow$ of `upwind_drifts` at
$q_1 = q_2 = p$ are drawn next to the rates of a split term by term, the
order drift $\varphi q^*$ and the demand $D$. Everything is computed by the
public methods of the class.
"""

from typing import Any

import torch

from meanflux import OrderRateHamiltonian

__all__ = ["figure", "splitting"]

_MOMENTA = (-4.0, 2.0, 61)
_FILLS = (1.0, 0.6, 0.3, 0.0)
_DEMANDS = (0.5, 1.0, 2.0)
_DIGITS = 4


def splitting(fill: float, demand: float) -> dict[str, list[float]]:
    r"""Return the splitting and the drifts of one fill factor and demand.

    Args:
        fill: Fill factor $\varphi$.
        demand: Demand rate $D$.

    Returns:
        $H_0$, its decreasing and increasing parts, the two upwind drifts,
        and the order drift $\varphi q^*$, at every momentum of the figure.
    """
    hamiltonian = OrderRateHamiltonian(1.0, 0.0, 0.0, dtype=torch.float64)
    momentum = torch.linspace(*_MOMENTA, dtype=torch.float64)
    zero = torch.zeros_like(momentum)
    upward, downward = hamiltonian.upwind_drifts(momentum, momentum, demand, fill)
    series = {
        "hamiltonian": hamiltonian.numerical_hamiltonian(
            momentum, momentum, demand, fill
        ),
        "decreasing": hamiltonian.numerical_hamiltonian(momentum, zero, demand, fill),
        "increasing": hamiltonian.numerical_hamiltonian(zero, momentum, demand, fill),
        "upward": upward,
        "downward": downward,
        "orders": fill * hamiltonian.order_rate(momentum, fill),
    }
    return {
        name: [round(value, _DIGITS) for value in tensor.tolist()]
        for name, tensor in series.items()
    }


def figure() -> dict[str, Any]:
    """Return the data of the Hamiltonian figure.

    Returns:
        The momenta, the fill factors, the demands, and the splitting of
        every pair of them, keyed by their positions.
    """
    momenta = torch.linspace(*_MOMENTA, dtype=torch.float64).tolist()
    return {
        "momenta": [round(value, _DIGITS) for value in momenta],
        "fills": list(_FILLS),
        "demands": list(_DEMANDS),
        "cases": {
            f"{fill_index}-{demand_index}": splitting(fill, demand)
            for fill_index, fill in enumerate(_FILLS)
            for demand_index, demand in enumerate(_DEMANDS)
        },
    }
