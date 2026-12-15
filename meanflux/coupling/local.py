r"""Local coupling cost of a firm and the density of its peers at its state.

`LocalCouplingCost` charges a firm for the density of the population at its
own inventory level,

$$
f(x, m) = \lambda \, m(x) ,
$$

the local coupling $f(x, m) = F\big(m(x)\big)$ of Lasry and Lions (2007)
with the linear congestion function $F(m) = \lambda m$. The firms are
averse to crowds, so the cost spreads the population over inventory
levels. Since

$$
\int \big( f(x, m_1) - f(x, m_2) \big) \, (m_1 - m_2)(x) \, dx
= \lambda \int (m_1 - m_2)^2 \, dx ,
$$

the cost is monotone for $\lambda \ge 0$ and strictly monotone for
$\lambda > 0$, and the equilibrium is then unique.

On the grid the density is constant on each cell, so the average of $f$
over cell $i$ is $\lambda m_i$, and the pairing above becomes
$\lambda h \sum_i (m_{1,i} - m_{2,i})^2$. The discrete system of Achdou and
Capuzzo-Dolcetta (2010) is monotone in the same sense, so it has at most
one solution.

The name follows the literature: "local" refers to the dependence on
$m(x)$ alone, as opposed to a nonlocal coupling through a functional of the
whole density, such as the mean of `meanflux.MeanTargetCouplingCost`.
Models where the cost of the control grows with the density, which some
papers also call congestion, change the Hamiltonian instead and are not
coupling costs.

References:
    J.-M. Lasry and P.-L. Lions (2007). Mean field games. *Japanese Journal
    of Mathematics*, 2(1), 229-260.

    Y. Achdou and I. Capuzzo-Dolcetta (2010). Mean field games: numerical
    methods. *SIAM Journal on Numerical Analysis*, 48(3), 1136-1162.
"""

import torch

from meanflux.core.coupling_cost_base import CouplingCost

__all__ = ["LocalCouplingCost"]


class LocalCouplingCost(CouplingCost):
    r"""Local coupling cost $f(x, m) = \lambda \, m(x)$.

    The firm pays in proportion to the density of its peers at its own
    inventory level (see the module description).

    Args:
        congestion_cost: Cost $\lambda \ge 0$ per unit of density, per node,
            shape `(*batch, V)` or a scalar.
        validate: Check that the coefficient is finite and nonnegative. The
            check reads its values, which synchronises the device with the
            host.
        device: Device of the coefficient given as a Python number.
        dtype: Dtype of the coefficient given as a Python number.

    Raises:
        TypeError: If the coefficient is neither a tensor nor a real number,
            or a tensor that is not floating point.
        ValueError: If a Python number is not finite or, with `validate`, a
            value is out of range.

    Example:
        Half of the mass in one cell of width 1, so that the firms there pay
        twice the density.

        >>> import torch
        >>> from meanflux import Grid, LocalCouplingCost
        >>> grid = Grid(lower=0.0, upper=4.0, size=5)
        >>> density = torch.tensor([[0.0, 0.25, 0.5, 0.25, 0.0]], dtype=torch.float64)
        >>> coupling_cost = LocalCouplingCost(2.0, dtype=torch.float64)
        >>> coupling_cost(density, grid=grid)
        tensor([[0.0000, 0.5000, 1.0000, 0.5000, 0.0000]], dtype=torch.float64)
    """

    congestion_cost: torch.Tensor

    def __init__(
        self,
        congestion_cost: torch.Tensor | float,
        *,
        validate: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Register the coefficient and check it."""
        super().__init__()
        self._register_coefficient(
            "congestion_cost", congestion_cost, device=device, dtype=dtype
        )
        self._check_coefficients(nonnegative=("congestion_cost",), validate=validate)

    def _cell_cost(
        self, points: torch.Tensor, density: torch.Tensor, spacing: float
    ) -> torch.Tensor:
        return self._node("congestion_cost") * density
