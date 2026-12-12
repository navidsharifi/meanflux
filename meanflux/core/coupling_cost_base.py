r"""Base class of the costs that couple a firm to the density of its peers.

In a mean field game the running cost of a firm may depend on the
distribution of the population, through a coupling cost $f(x, m)$ added to
the running cost $\ell(x)$ of the Hamiltonian (Lasry and Lions, 2007). The
Hamilton-Jacobi-Bellman equation of a node then reads

$$
-\partial_t u - \nu \, \partial_{xx} u + H(x, \partial_x u) = f\big(x, m(t)\big) ,
$$

with $H = H_0 - \ell$ as in `meanflux.core.Hamiltonian`, and the density
$m(t)$ of the same time. When $f$ is monotone in the sense of Lasry and
Lions,

$$
\int \big( f(x, m_1) - f(x, m_2) \big) \, (m_1 - m_2)(dx) \ge 0 ,
$$

the equilibrium is unique.

The scheme reads grid point $x_i$ as the cell $[x_i - h/2, x_i + h/2]$, on
which the density is constant (see `meanflux.numerics.operators`). A
coupling cost returns the average of $f(\cdot, m)$ over each cell, as
`Hamiltonian.running_cost` does for $\ell$.

References:
    J.-M. Lasry and P.-L. Lions (2007). Mean field games. *Japanese Journal
    of Mathematics*, 2(1), 229-260.
"""

from abc import ABC, abstractmethod

import torch
from torch import nn

from meanflux.core._coefficients import (
    check_coefficients,
    coefficient_device,
    coefficient_dtypes,
    register_coefficient,
)
from meanflux.core.grid import Grid

__all__ = ["CouplingCost"]


class CouplingCost(nn.Module, ABC):
    r"""Coupling cost $f(x, m)$ of a firm and the density of its peers.

    A subclass registers its coefficients with `_register_coefficient`,
    per node with shape `(*batch, V)` or as scalars, and implements
    `_cell_cost`, which holds the formula only. `forward` checks the
    density, computes in the `meanflux.core.working_dtype` of the density
    and the coefficients, and returns the promoted dtype of both.

    Call an instance as `coupling_cost(density, grid=grid)`, which runs
    `forward`.
    """

    def forward(self, density: torch.Tensor, *, grid: Grid) -> torch.Tensor:
        r"""Return the average of $f(\cdot, m)$ over each cell of the grid.

        Args:
            density: Density $m$ at the grid points, shape `(*batch, V, n)`,
                constant on each cell.
            grid: Grid of the state, with `n` points.

        Returns:
            The averages, with the broadcast shape of the density and the
            coefficients, on the device of the density.

        Raises:
            ValueError: If the density has no grid dimension or a size other
                than that of the grid, or lives on another device than the
                coefficients.
        """
        if density.dim() < 2 or density.shape[-1] != grid.size:
            raise ValueError(
                f"Expected density of shape (*batch, V, {grid.size}), "
                f"got {tuple(density.shape)}."
            )
        if density.device != coefficient_device(self):
            raise ValueError(
                f"Expected density on {coefficient_device(self)}, got {density.device}."
            )
        work, result = coefficient_dtypes(self, density)
        points = grid.points(dtype=work, device=density.device)
        return self._cell_cost(points, density.to(work), grid.spacing).to(result)

    @abstractmethod
    def _cell_cost(
        self, points: torch.Tensor, density: torch.Tensor, spacing: float
    ) -> torch.Tensor:
        r"""Return the average of $f(\cdot, m)$ over the cells around `points`.

        Args:
            points: Grid points in the working dtype, shape `(n,)`.
            density: Density in the working dtype, shape `(*batch, V, n)`.
            spacing: Grid spacing $h$.
        """

    def _register_coefficient(
        self,
        name: str,
        value: torch.Tensor | float,
        *,
        device: torch.device | str | None,
        dtype: torch.dtype | None,
    ) -> None:
        """Register a coefficient as a parameter, a buffer or a new buffer.

        Raises:
            TypeError: If `value` is neither a tensor nor a real number.
            ValueError: If a Python number is not finite.
        """
        register_coefficient(self, name, value, device=device, dtype=dtype)

    def _check_coefficients(
        self,
        *,
        positive: tuple[str, ...] = (),
        nonnegative: tuple[str, ...] = (),
        finite: tuple[str, ...] = (),
        validate: bool,
    ) -> None:
        """Check the registered coefficients, their values only if `validate`.

        Raises:
            TypeError: If the coefficients are not real floating-point
                tensors of one dtype.
            ValueError: If they are on different devices, their shapes do
                not broadcast, or, with `validate`, a value is out of range.
        """
        check_coefficients(
            self,
            positive=positive,
            nonnegative=nonnegative,
            finite=finite,
            validate=validate,
        )

    def _node(self, name: str) -> torch.Tensor:
        """Return the coefficient `name` with a trailing grid dimension."""
        coefficient: torch.Tensor = getattr(self, name)
        return coefficient.unsqueeze(-1)
