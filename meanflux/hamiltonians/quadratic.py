r"""Hamiltonians with a quadratic cost of ordering.

Both Hamiltonians here charge $L(q) = c \, q^2 / 2$ for the order rate $q$,
so with the curvature $k = \varphi^2 / c$ the momentum part $H_0$ is a
parabola, or a parabola joined to a line.

`OrderRateHamiltonian` is the model of the research proposal. Orders are
nonnegative, $Q = [0, \infty)$, and the running cost charges holding and
backlog linearly,

$$
H_0(p) = D \, p + \frac{k}{2} (p^-)^2 , \qquad
q^*(p) = \frac{\varphi \, p^-}{c} , \qquad
\ell(x) = h \, x^+ + b \, x^- .
$$

`LinearQuadraticHamiltonian` drops the sign constraint, $Q = \mathbb{R}$,
and charges the squared deviation from a target $\bar x$,

$$
H_0(p) = D \, p + \frac{k}{2} p^2 , \qquad
q^*(p) = -\frac{\varphi \, p}{c} , \qquad
\ell(x) = \frac{h}{2} (x - \bar x)^2 .
$$

With $\varphi \equiv 1$ it is a linear-quadratic game whose equilibrium is
Gaussian, the exact test case of the solvers.

In both cases $\partial_p H_0 < 0$ only where $H_0$ is the parabola of
curvature $k$, provided the demand is nonnegative for
`OrderRateHamiltonian`. There the nonincreasing part of the Engquist-Osher
splitting is $H_\downarrow(p) = \min(\partial_p H_0(p), 0)^2 / (2k)$, up to a
constant. With no fill, $\varphi = 0$, the curvature vanishes and so does
$\min(\partial_p H_0, 0)$, and the division is masked out so that values
and gradients stay finite.

The cell averages of the running cost are exact. For the linear costs the
average of $x^+$ over a cell $[l, r]$ is $x_i$ when $l \ge 0$, $r^2 / (2h)$
when $l < 0 < r$ and zero when $r \le 0$. For the quadratic cost it is
$\tfrac{h}{2} \big((x_i - \bar x)^2 + h^2 / 12\big)$, with $h$ there the
grid spacing.
"""

import torch

from meanflux.core._kinks import negative_part, positive_part
from meanflux.core.hamiltonian_base import Hamiltonian

__all__ = ["LinearQuadraticHamiltonian", "OrderRateHamiltonian"]


_Prepared = tuple[torch.Tensor | float, ...]


def _prepare(
    ordering_cost: torch.Tensor,
    demand: torch.Tensor | float,
    fill: torch.Tensor | float,
) -> _Prepared:
    r"""Return $(D, \varphi, k, 1 / (2k))$ for one call, with $k = \varphi^2 / c$.

    The reciprocal is masked to zero where $k = 0$, which happens without
    fill. There $\min(\partial_p H_0, 0)$ vanishes too, provided the demand is
    nonnegative, so the decreasing part is zero, and the double
    `torch.where` keeps its gradient finite instead of `nan`.
    """
    curvature = fill * fill / ordering_cost
    filled = curvature > 0
    safe = torch.where(filled, curvature, torch.ones_like(curvature))
    inverse = torch.where(filled, 0.5 / safe, torch.zeros_like(curvature))
    return demand, fill, curvature, inverse


def _decreasing_part(
    slope: torch.Tensor, inverse: torch.Tensor | float
) -> torch.Tensor:
    r"""Return $\min(s, 0)^2 / (2k)$ from the slope $s$ and $1 / (2k)$."""
    descent = torch.where(slope < 0, slope, slope.new_zeros(()))
    return descent * descent * inverse


class OrderRateHamiltonian(Hamiltonian):
    r"""Hamiltonian of a firm that orders at a nonnegative rate.

    $H(x, p) = D p + \tfrac{\varphi^2}{2c} (p^-)^2 - h x^+ - b x^-$, the
    model of the research proposal (see the module description).

    Args:
        ordering_cost: Cost $c > 0$ of ordering, per node, shape
            `(*batch, V)` or a scalar.
        holding_cost: Cost $h \ge 0$ per unit of stock and time.
        backlog_cost: Penalty $b \ge 0$ per unit of backlog and time.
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
        The optimal order rate of three nodes at a momentum of $-1$, with
        full fill.

        >>> import torch
        >>> from meanflux import OrderRateHamiltonian
        >>> hamiltonian = OrderRateHamiltonian(
        ...     torch.tensor([1.0, 2.0, 4.0]), holding_cost=0.1, backlog_cost=1.0
        ... )
        >>> momentum = torch.full((3, 1), -1.0)
        >>> hamiltonian.order_rate(momentum).squeeze(-1)
        tensor([1.0000, 0.5000, 0.2500])
    """

    ordering_cost: torch.Tensor
    holding_cost: torch.Tensor
    backlog_cost: torch.Tensor

    def __init__(
        self,
        ordering_cost: torch.Tensor | float,
        holding_cost: torch.Tensor | float,
        backlog_cost: torch.Tensor | float,
        *,
        validate: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Register the coefficients and check them."""
        super().__init__()
        for name, value in (
            ("ordering_cost", ordering_cost),
            ("holding_cost", holding_cost),
            ("backlog_cost", backlog_cost),
        ):
            self._register_coefficient(name, value, device=device, dtype=dtype)
        self._check_coefficients(
            positive=("ordering_cost",),
            nonnegative=("holding_cost", "backlog_cost"),
            validate=validate,
        )

    def _prepare(
        self, demand: torch.Tensor | float, fill: torch.Tensor | float
    ) -> _Prepared:
        return _prepare(self._node("ordering_cost"), demand, fill)

    def _momentum_part(
        self, momentum: torch.Tensor, prepared: _Prepared
    ) -> torch.Tensor:
        demand, _, curvature, _ = prepared
        # min(p, 0) squared is (p^-)^2, and it saves a negation.
        below = torch.where(momentum < 0, momentum, momentum.new_zeros(()))
        # Separate products and one sum, not `addcmul`. Each is rounded on its
        # own, so a batched call equals a looped one bit for bit on every
        # platform, which a fused kernel does not guarantee.
        return demand * momentum + 0.5 * curvature * below * below

    def _slope(self, momentum: torch.Tensor, prepared: _Prepared) -> torch.Tensor:
        demand, _, curvature, _ = prepared
        below = torch.where(momentum < 0, momentum, momentum.new_zeros(()))
        return demand + curvature * below

    def _decreasing_part(
        self, momentum: torch.Tensor, slope: torch.Tensor, prepared: _Prepared
    ) -> torch.Tensor:
        return _decreasing_part(slope, prepared[3])

    def _order_rate(self, momentum: torch.Tensor, prepared: _Prepared) -> torch.Tensor:
        fill = prepared[1]
        return fill * negative_part(momentum) / self._node("ordering_cost")

    def _cost(self, points: torch.Tensor) -> torch.Tensor:
        return self._node("holding_cost") * positive_part(points) + self._node(
            "backlog_cost"
        ) * negative_part(points)

    def _cell_cost(self, points: torch.Tensor, spacing: float) -> torch.Tensor:
        left = points - 0.5 * spacing
        right = points + 0.5 * spacing
        zero = points.new_zeros(())
        # Average of x^+ and of x^- over [left, right], exact in every cell.
        stock = torch.where(
            left >= 0,
            points,
            torch.where(right > 0, right * right / (2.0 * spacing), zero),
        )
        backlog = torch.where(
            right <= 0,
            -points,
            torch.where(left < 0, left * left / (2.0 * spacing), zero),
        )
        return self._node("holding_cost") * stock + self._node("backlog_cost") * backlog


class LinearQuadraticHamiltonian(Hamiltonian):
    r"""Hamiltonian of the linear-quadratic test case.

    $H(x, p) = D p + \tfrac{\varphi^2}{2c} p^2 - \tfrac{h}{2} (x - \bar x)^2$,
    with unconstrained orders (see the module description).

    Args:
        ordering_cost: Cost $c > 0$ of ordering, per node, shape
            `(*batch, V)` or a scalar.
        deviation_cost: Cost $h \ge 0$ of the squared deviation from the
            target.
        target: Target inventory $\bar x$.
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
        >>> import torch
        >>> from meanflux import Grid, LinearQuadraticHamiltonian
        >>> hamiltonian = LinearQuadraticHamiltonian(
        ...     1.0, deviation_cost=2.0, target=0.0, dtype=torch.float64
        ... )
        >>> hamiltonian.running_cost(Grid(lower=-1.0, upper=1.0, size=3))
        tensor([1.0833, 0.0833, 1.0833], dtype=torch.float64)
    """

    ordering_cost: torch.Tensor
    deviation_cost: torch.Tensor
    target: torch.Tensor

    def __init__(
        self,
        ordering_cost: torch.Tensor | float,
        deviation_cost: torch.Tensor | float,
        target: torch.Tensor | float,
        *,
        validate: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Register the coefficients and check them."""
        super().__init__()
        for name, value in (
            ("ordering_cost", ordering_cost),
            ("deviation_cost", deviation_cost),
            ("target", target),
        ):
            self._register_coefficient(name, value, device=device, dtype=dtype)
        self._check_coefficients(
            positive=("ordering_cost",),
            nonnegative=("deviation_cost",),
            finite=("target",),
            validate=validate,
        )

    def _prepare(
        self, demand: torch.Tensor | float, fill: torch.Tensor | float
    ) -> _Prepared:
        return _prepare(self._node("ordering_cost"), demand, fill)

    def _momentum_part(
        self, momentum: torch.Tensor, prepared: _Prepared
    ) -> torch.Tensor:
        demand, _, curvature, _ = prepared
        return demand * momentum + 0.5 * curvature * momentum * momentum

    def _slope(self, momentum: torch.Tensor, prepared: _Prepared) -> torch.Tensor:
        demand, _, curvature, _ = prepared
        return demand + curvature * momentum

    def _decreasing_part(
        self, momentum: torch.Tensor, slope: torch.Tensor, prepared: _Prepared
    ) -> torch.Tensor:
        return _decreasing_part(slope, prepared[3])

    def _order_rate(self, momentum: torch.Tensor, prepared: _Prepared) -> torch.Tensor:
        fill = prepared[1]
        return -fill * momentum / self._node("ordering_cost")

    def _cost(self, points: torch.Tensor) -> torch.Tensor:
        deviation = points - self._node("target")
        return 0.5 * self._node("deviation_cost") * deviation * deviation

    def _cell_cost(self, points: torch.Tensor, spacing: float) -> torch.Tensor:
        deviation = points - self._node("target")
        spread = spacing * spacing / 12.0
        return 0.5 * self._node("deviation_cost") * (deviation * deviation + spread)
