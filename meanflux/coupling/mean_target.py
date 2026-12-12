r"""Coupling cost of a firm that tracks a multiple of the mean inventory.

`MeanTargetCouplingCost` charges the squared distance between the
inventory of a firm and a multiple $\theta$ of the mean inventory of its
peers,

$$
f(x, m) = \frac{\kappa}{2} \big( x - \theta \, \bar m \big)^2 , \qquad
\bar m = \int x \, m(dx) ,
$$

the cost of the linear-quadratic games of Huang, Caines and Malhamé
(2007) and Bensoussan, Frehse and Yam (2013). With the
`meanflux.LinearQuadraticHamiltonian` and full fill, the equilibrium stays
Gaussian when the initial density is Gaussian, and a Riccati equation and a
linear two-point boundary value problem for the mean give it in closed
form. That makes the pair the exact test case of the solvers.

Since $f(x, m_1) - f(x, m_2)$ is affine in $x$ with slope
$-\kappa \theta (\bar m_1 - \bar m_2)$, and a difference of densities has
mass zero,

$$
\int \big( f(x, m_1) - f(x, m_2) \big) \, (m_1 - m_2)(dx)
= -\kappa \, \theta \, (\bar m_1 - \bar m_2)^2 .
$$

The cost is monotone in the sense of Lasry and Lions when
$\kappa \theta \le 0$, when firms keep away from the mean. For
$\theta > 0$ firms herd, and the equilibrium is unique only as long as the
boundary value problem for the mean has a unique solution.

On the grid, the mean is $\bar m = h \sum_i x_i m_i$, exact for the density
that is constant on each cell, and the average of $f$ over cell $i$ is
$\tfrac{\kappa}{2} \big( (x_i - \theta \bar m)^2 + h^2 / 12 \big)$.

References:
    M. Huang, P. E. Caines and R. P. Malhamé (2007). Large-population
    cost-coupled LQG problems with nonuniform agents: individual-mass
    behavior and decentralized $\varepsilon$-Nash equilibria. *IEEE
    Transactions on Automatic Control*, 52(9), 1560-1571.

    A. Bensoussan, J. Frehse and P. Yam (2013). *Mean Field Games and Mean
    Field Type Control Theory*. SpringerBriefs in Mathematics. Springer.
"""

import torch

from meanflux.core.coupling_cost_base import CouplingCost
from meanflux.numerics.quadrature import midpoint

__all__ = ["MeanTargetCouplingCost"]


class MeanTargetCouplingCost(CouplingCost):
    r"""Coupling cost $f(x, m) = \tfrac{\kappa}{2} (x - \theta \bar m)^2$.

    The firm pays for the distance to a multiple of the mean inventory
    $\bar m$ of the population (see the module description).

    Args:
        deviation_cost: Cost $\kappa \ge 0$ of the squared deviation from
            the target, per node, shape `(*batch, V)` or a scalar.
        mean_weight: Weight $\theta$ of the mean inventory in the target.
        validate: Check that the coefficients are finite and in range. The
            check reads their values, which synchronises the device with
            the host.
        device: Device of the coefficients given as Python numbers.
        dtype: Dtype of the coefficients given as Python numbers.

    Raises:
        TypeError: If a coefficient is neither a tensor nor a real number,
            or the tensors are not floating point of one dtype.
        ValueError: If the coefficients are on different devices, their
            shapes do not broadcast, a Python number is not finite, or,
            with `validate`, a value is out of range.

    Example:
        Firms that track half the mean inventory, with all of the mass at
        $x = 2$, so that the target is 1.

        >>> import torch
        >>> from meanflux import Grid, MeanTargetCouplingCost
        >>> grid = Grid(lower=0.0, upper=4.0, size=5)
        >>> density = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0]], dtype=torch.float64)
        >>> coupling_cost = MeanTargetCouplingCost(2.0, 0.5, dtype=torch.float64)
        >>> coupling_cost(density, grid=grid)
        tensor([[1.0833, 0.0833, 1.0833, 4.0833, 9.0833]], dtype=torch.float64)
    """

    deviation_cost: torch.Tensor
    mean_weight: torch.Tensor

    def __init__(
        self,
        deviation_cost: torch.Tensor | float,
        mean_weight: torch.Tensor | float,
        *,
        validate: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Register the coefficients and check them."""
        super().__init__()
        for name, value in (
            ("deviation_cost", deviation_cost),
            ("mean_weight", mean_weight),
        ):
            self._register_coefficient(name, value, device=device, dtype=dtype)
        self._check_coefficients(
            nonnegative=("deviation_cost",),
            finite=("mean_weight",),
            validate=validate,
        )

    def _cell_cost(
        self, points: torch.Tensor, density: torch.Tensor, spacing: float
    ) -> torch.Tensor:
        mean = midpoint(points * density, spacing=spacing).unsqueeze(-1)
        deviation = points - self._node("mean_weight") * mean
        spread = spacing * spacing / 12.0
        return 0.5 * self._node("deviation_cost") * (deviation * deviation + spread)
