"""Reference solutions and test problems for the MeanFlux test suite.

The routines here are deliberately simple and independent of the package,
so that a test compares the package against a different computation of the
same quantity.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction

import torch


def legendre_hamiltonian(
    momentum: float,
    *,
    demand: float,
    fill_factor: float,
    ordering_cost: float,
    nonnegative_orders: bool,
) -> tuple[float, float]:
    r"""Maximise $-(\varphi q - D) p - c q^2 / 2$ over the order rate numerically.

    SciPy's bounded scalar minimiser searches the order rate, on $[0, Q]$
    for nonnegative orders and on $[-Q, Q]$ otherwise, with $Q$ large
    enough to contain the maximiser. It shares no formula with the package.

    Args:
        momentum: Momentum $p$.
        demand: Demand rate $D$.
        fill_factor: Fill factor $\varphi$.
        ordering_cost: Cost $c > 0$ of ordering.
        nonnegative_orders: Whether orders must be nonnegative.

    Returns:
        The maximum $H_0(p)$ and the maximiser $q^*(p)$.
    """
    # SciPy is a test dependency only. `tools.figures` imports this module in
    # the documentation build, which does not install it.
    from scipy import optimize

    def loss(rate: float) -> float:
        return (fill_factor * rate - demand) * momentum + 0.5 * ordering_cost * rate**2

    bound = 10.0 * (1.0 + abs(fill_factor * momentum) / ordering_cost)
    lower = 0.0 if nonnegative_orders else -bound
    result = optimize.minimize_scalar(
        loss, bounds=(lower, bound), method="bounded", options={"xatol": 1e-12}
    )
    rate = float(result.x)
    if nonnegative_orders and loss(0.0) <= loss(rate):
        rate = 0.0
    return -loss(rate), rate


def engquist_osher_integral(
    slope: Callable[[float], float],
    momentum_part: Callable[[float], float],
    forward_difference: float,
    backward_difference: float,
) -> float:
    r"""Return $H_0(0) + \int_0^{q_2} (H_0')^+ + \int_0^{q_1} (H_0')^-$ by quadrature.

    This is the definition of the Engquist-Osher numerical Hamiltonian, with
    the integrals computed by `scipy.integrate.quad` instead of a closed
    form.

    Args:
        slope: $H_0'$, a function of one momentum.
        momentum_part: $H_0$, a function of one momentum.
        forward_difference: $q_1$.
        backward_difference: $q_2$.

    Returns:
        $g(q_1, q_2)$.
    """
    from scipy import integrate

    def rising(value: float) -> float:
        return max(slope(value), 0.0)

    def falling(value: float) -> float:
        return min(slope(value), 0.0)

    options = {"epsabs": 1e-13, "epsrel": 1e-13, "limit": 200}
    up = integrate.quad(rising, 0.0, backward_difference, **options)[0]
    down = integrate.quad(falling, 0.0, forward_difference, **options)[0]
    return momentum_part(0.0) + float(up) + float(down)


def cell_average(
    function: Callable[[float], float], centre: float, spacing: float
) -> float:
    """Average `function` over the cell of width `spacing` around `centre`.

    Zero is passed to `scipy.integrate.quad` as a break point when it lies
    in the cell, where the running costs of MeanFlux have their kink.

    Args:
        function: Integrand of one state.
        centre: Centre of the cell.
        spacing: Width of the cell.

    Returns:
        The average.
    """
    from scipy import integrate

    left, right = centre - spacing / 2, centre + spacing / 2
    points = [0.0] if left < 0.0 < right else None
    value = integrate.quad(
        function, left, right, points=points, epsabs=1e-14, epsrel=1e-13
    )[0]
    return float(value) / spacing


def exact_partial_moment(
    density: Sequence[float],
    threshold: float,
    *,
    lower: float,
    spacing: float,
    order: int,
) -> float:
    r"""Integrate $(a - x)^k$ against a cell-constant density in exact arithmetic.

    Cell $i$ is $[x_i - h/2, x_i + h/2]$ with $x_i = x_{\min} + i h$, and its
    part below $a$ contributes $m_i \left((a - l)^{k+1} - (a - t)^{k+1}\right)
    / (k + 1)$ with $l$ its left face and $t = \min(a, x_i + h/2)$. Every
    float is converted to a `Fraction`, so the only rounding is the final
    conversion to `float`.

    Args:
        density: Cell values $m_i$.
        threshold: Threshold $a$.
        lower: First grid point $x_{\min}$.
        spacing: Grid spacing $h$.
        order: Order $k \ge 0$.

    Returns:
        The lower partial moment, rounded once to float64.
    """
    step = Fraction(spacing)
    target = Fraction(threshold)
    total = Fraction(0)
    for index, value in enumerate(density):
        centre = Fraction(lower) + index * step
        left = centre - step / 2
        top = min(centre + step / 2, target)
        if top > left:
            total += (
                Fraction(value)
                * ((target - left) ** (order + 1) - (target - top) ** (order + 1))
                / (order + 1)
            )
    return float(total)


def gaussian_partial_moment(
    threshold: float, *, mean: float, deviation: float, order: int
) -> float:
    r"""Return the lower partial moment of order 0 or 1 of a Gaussian law.

    With $z = (a - \mu) / \sigma$, order 0 is $\Phi(z)$ and order 1 is
    $(a - \mu) \Phi(z) + \sigma \varphi(z)$.

    Args:
        threshold: Threshold $a$.
        mean: Mean $\mu$.
        deviation: Standard deviation $\sigma$.
        order: 0 or 1.

    Returns:
        The moment.
    """
    z = (threshold - mean) / deviation
    cdf = 0.5 * math.erfc(-z / math.sqrt(2.0))
    if order == 0:
        return cdf
    pdf = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return (threshold - mean) * cdf + deviation * pdf


def gaussian_density(
    points: torch.Tensor, spacing: float, *, mean: float, deviation: float
) -> torch.Tensor:
    r"""Return a Gaussian density at grid points, of mass one on the grid.

    The values are computed in float64 and rescaled so that $h \sum_i m_i$,
    the mass that the upwind Fokker-Planck step conserves, is one.

    Args:
        points: Uniform grid points, shape `(n,)`.
        spacing: Their spacing $h$.
        mean: Mean of the law.
        deviation: Standard deviation of the law.

    Returns:
        The density, with the shape, dtype and device of `points`.
    """
    centred = (points.to(torch.float64) - mean) / deviation
    density = torch.exp(-0.5 * centred * centred)
    return (density / (spacing * density.sum())).to(points.dtype)


@dataclass(frozen=True)
class LinearQuadraticEquilibrium:
    r"""Gaussian equilibrium of the mean-target linear-quadratic game.

    The value function is $u(t, x) = \tfrac12 P(t) x^2 + s(t) x + r(t)$ and
    the density at time $t$ is the normal law of mean $\bar m(t)$ and
    variance $\Sigma(t)$. Each attribute holds the values at the time points
    $t_n = n T / N_t$, shape `(Nt + 1,)`, in float64.
    """

    curvature: torch.Tensor
    slope: torch.Tensor
    offset: torch.Tensor
    mean: torch.Tensor
    variance: torch.Tensor

    def value(self, points: torch.Tensor) -> torch.Tensor:
        """Return $u(t_n, x_i)$, shape `(Nt + 1, n)`."""
        x = points.to(torch.float64)
        return (
            0.5 * self.curvature[:, None] * x * x
            + self.slope[:, None] * x
            + self.offset[:, None]
        )

    def density(self, points: torch.Tensor) -> torch.Tensor:
        """Return the normal density at $(t_n, x_i)$, shape `(Nt + 1, n)`."""
        x = points.to(torch.float64)
        variance = self.variance[:, None]
        centred = x - self.mean[:, None]
        return torch.exp(-0.5 * centred * centred / variance) / torch.sqrt(
            2.0 * math.pi * variance
        )

    def errors(
        self,
        value: torch.Tensor,
        density: torch.Tensor,
        order_rate: torch.Tensor,
        *,
        points: torch.Tensor,
        spacing: float,
        ordering_cost: float,
        bulk: tuple[float, float] = (-2.5, 4.0),
    ) -> dict[str, float]:
        r"""Return the largest errors of a discrete solution against this one.

        The value and the order rate $q^* = -(P x + s) / c$ are compared at
        time zero on the points inside `bulk`, away from the ends of the
        grid, where the reflecting boundary of the scheme departs from the
        whole line. The mean and the variance of the density, by the
        midpoint rule, are compared at every time point.

        Args:
            value: Discrete value function, shape `(Nt + 1, n)`.
            density: Discrete density, shape `(Nt + 1, n)`.
            order_rate: Discrete order rate, shape `(Nt + 1, n)`.
            points: Grid points, shape `(n,)`.
            spacing: Grid spacing $h$.
            ordering_cost: Cost $c$ of ordering.
            bulk: Open interval of the points where the value and the order
                rate are compared.

        Returns:
            The largest absolute errors of the value, the order rate, the
            mean and the variance, by name.
        """
        x = points.to(torch.float64)
        inside = (x > bulk[0]) & (x < bulk[1])
        exact_rate = -(self.curvature[0] * x + self.slope[0]) / ordering_cost
        mean = (x * density).sum(dim=-1) * spacing
        variance = ((x - mean[:, None]) ** 2 * density).sum(dim=-1) * spacing
        return {
            "value": float((value[0] - self.value(x)[0])[inside].abs().max()),
            "order_rate": float((order_rate[0] - exact_rate)[inside].abs().max()),
            "mean": float((mean - self.mean).abs().max()),
            "variance": float((variance - self.variance).abs().max()),
        }


def linear_quadratic_equilibrium(
    *,
    horizon: float,
    steps: int,
    ordering_cost: float,
    deviation_cost: float,
    target: float,
    coupling_deviation_cost: float,
    mean_weight: float,
    demand: float,
    volatility: float,
    initial_mean: float,
    initial_variance: float,
    terminal_curvature: float = 0.0,
    terminal_slope: float = 0.0,
    substeps: int = 100,
) -> LinearQuadraticEquilibrium:
    r"""Solve the mean-target linear-quadratic game on the whole line.

    The firm controls $dX = (q - D) dt + \sigma dW$ and pays
    $\tfrac{c}{2} q^2 + \tfrac{h}{2} (x - \bar x)^2
    + \tfrac{\kappa}{2} (x - \theta \bar m)^2$ per unit of time, and
    $\tfrac{a}{2} x^2 + b x$ at the horizon $T$. The quadratic ansatz turns
    the HJB equation into

    $$
    P' = P^2 / c - (h + \kappa) , \qquad
    s' = D P + P s / c + h \bar x + \kappa \theta \bar m , \qquad
    r' = -\nu P + D s + \frac{s^2}{2c} - \frac{h \bar x^2}{2}
        - \frac{\kappa \theta^2 \bar m^2}{2} ,
    $$

    with $P(T) = a$, $s(T) = b$, $r(T) = 0$ and $\nu = \sigma^2 / 2$. Under
    the optimal drift $-(P x + s) / c - D$ the mean and the variance of a
    Gaussian density follow

    $$
    \bar m' = -(P \bar m + s) / c - D , \qquad
    \Sigma' = -2 P \Sigma / c + \sigma^2 ,
    $$

    from $\bar m(0)$ and $\Sigma(0)$. The pair $(\bar m, s)$ solves a linear
    two-point boundary value problem. Its decoupling field
    $s = (Q - P) \bar m + \eta$ gives a second Riccati equation
    $Q' = Q^2 / c - (h + \kappa - \kappa \theta)$ with $Q(T) = a$, and
    $\eta' = Q \eta / c + D Q + h \bar x$ with $\eta(T) = b$, so that
    $\bar m' = -(Q \bar m + \eta) / c - D$. $P$ and $Q$ have the closed form
    of a Riccati equation with constant coefficients. $\eta$ is integrated
    backward and $\bar m$, $\Sigma$ and $r$ forward, each in its stable
    direction, by the classical Runge-Kutta method with `substeps` steps
    per time step, in Python floats. The equilibrium exists and is unique
    when $h + \kappa (1 - \theta) > 0$.

    Args:
        horizon: Horizon $T > 0$.
        steps: Number of time steps $N_t$ of the returned values.
        ordering_cost: Cost $c > 0$ of ordering.
        deviation_cost: Cost $h \ge 0$ of the Hamiltonian's deviation.
        target: Target $\bar x$ of the Hamiltonian.
        coupling_deviation_cost: Cost $\kappa \ge 0$ of the coupling, with
            $h + \kappa > 0$.
        mean_weight: Weight $\theta$ of the mean in the coupling target,
            with $h + \kappa (1 - \theta) > 0$.
        demand: Demand rate $D$.
        volatility: Volatility $\sigma$.
        initial_mean: Mean $\bar m(0)$.
        initial_variance: Variance $\Sigma(0) > 0$.
        terminal_curvature: Curvature $a \ge 0$ of the terminal cost.
        terminal_slope: Slope $b$ of the terminal cost.
        substeps: Runge-Kutta steps per time step.

    Returns:
        The curvature $P$, slope $s$, offset $r$, mean and variance at the
        time points.
    """
    c, h, kappa = ordering_cost, deviation_cost, coupling_deviation_cost

    def riccati(rate: float) -> Callable[[float], float]:
        r"""Return the solution of $y' = y^2 / c - \alpha$ with $y(T) = a$."""
        beta = math.sqrt(rate * c)

        def solution(t: float) -> float:
            tangent = math.tanh(beta * (horizon - t) / c)
            return (
                beta
                * (terminal_curvature + beta * tangent)
                / (beta + terminal_curvature * tangent)
            )

        return solution

    curvature = riccati(h + kappa)
    closed_loop = riccati(h + kappa - kappa * mean_weight)
    count = steps * substeps
    dt = horizon / count

    def runge_kutta(
        rates: Callable[[int, list[float]], list[float]],
        state: list[float],
        index: int,
        step: float,
        direction: int,
    ) -> list[float]:
        """Take one step from the half-step point `index`, two half-steps on."""

        def shifted(slopes: list[float], scale: float) -> list[float]:
            return [y + scale * k for y, k in zip(state, slopes, strict=True)]

        k1 = rates(index, state)
        k2 = rates(index + direction, shifted(k1, step / 2))
        k3 = rates(index + direction, shifted(k2, step / 2))
        k4 = rates(index + 2 * direction, shifted(k3, step))
        return [
            y + step / 6 * (a + 2 * b + 2 * e + f)
            for y, a, b, e, f in zip(state, k1, k2, k3, k4, strict=True)
        ]

    # eta at every half step, j * dt / 2 for j = 0 ... 2 count, backward.
    def offset_rates(index: int, state: list[float]) -> list[float]:
        q = closed_loop(index * dt / 2)
        return [q * state[0] / c + demand * q + h * target]

    eta = [0.0] * (2 * count + 1)
    eta[-1] = terminal_slope
    for index in range(2 * count, 0, -1):
        eta[index - 1] = runge_kutta(offset_rates, [eta[index]], index, -dt / 2, -1)[0]

    def slope(index: int, mean: float) -> float:
        t = index * dt / 2
        return (closed_loop(t) - curvature(t)) * mean + eta[index]

    def forward_rates(index: int, state: list[float]) -> list[float]:
        mean, variance, _ = state
        t = index * dt / 2
        p, q, s_value = curvature(t), closed_loop(t), slope(index, mean)
        return [
            -(q * mean + eta[index]) / c - demand,
            -2.0 * p * variance / c + volatility * volatility,
            -0.5 * volatility * volatility * p
            + demand * s_value
            + s_value * s_value / (2.0 * c)
            - 0.5 * h * target * target
            - 0.5 * kappa * mean_weight * mean_weight * mean * mean,
        ]

    state = [initial_mean, initial_variance, 0.0]
    recorded = [[*state, slope(0, initial_mean)]]
    for step in range(count):
        state = runge_kutta(forward_rates, state, 2 * step, dt, 1)
        if (step + 1) % substeps == 0:
            recorded.append([*state, slope(2 * step + 2, state[0])])
    values = torch.tensor(recorded, dtype=torch.float64)
    times = torch.linspace(0.0, horizon, steps + 1, dtype=torch.float64).tolist()
    return LinearQuadraticEquilibrium(
        curvature=torch.tensor([curvature(t) for t in times], dtype=torch.float64),
        slope=values[:, 3],
        offset=values[:, 2] - values[-1, 2],
        mean=values[:, 0],
        variance=values[:, 1],
    )


@dataclass(frozen=True)
class ErgodicLinearQuadraticEquilibrium:
    r"""Stationary equilibrium of the mean-target linear-quadratic game.

    The value function is $u(x) = \tfrac12 P x^2 + s x$ up to a constant,
    the optimal order rate is $q^*(x) = -(P x + s) / c$, and the stationary
    density is the normal law of mean $\bar m$ and variance $\Sigma$, the
    stationary law of an Ornstein-Uhlenbeck process. All attributes are
    Python floats.
    """

    curvature: float
    slope: float
    mean: float
    variance: float
    ergodic_constant: float
    ordering_cost: float

    def value(self, points: torch.Tensor) -> torch.Tensor:
        r"""Return $\tfrac12 P x^2 + s x$ at the points, in float64."""
        x = points.to(torch.float64)
        return 0.5 * self.curvature * x * x + self.slope * x

    def order_rate(self, points: torch.Tensor) -> torch.Tensor:
        """Return the optimal order rate at the points, in float64."""
        x = points.to(torch.float64)
        return -(self.curvature * x + self.slope) / self.ordering_cost

    def density(self, points: torch.Tensor) -> torch.Tensor:
        """Return the normal density at the points, in float64."""
        centred = points.to(torch.float64) - self.mean
        return torch.exp(-0.5 * centred * centred / self.variance) / math.sqrt(
            2.0 * math.pi * self.variance
        )

    def errors(
        self,
        value: torch.Tensor,
        density: torch.Tensor,
        order_rate: torch.Tensor,
        ergodic_constant: torch.Tensor | float,
        *,
        points: torch.Tensor,
        spacing: float,
        deviations: float = 4.0,
    ) -> dict[str, float]:
        r"""Return the largest errors of a discrete solution against this one.

        The value, up to a constant, and the order rate are compared on the
        points within `deviations` standard deviations of the mean, away
        from the ends of the grid, where the reflecting boundary of the
        scheme departs from the whole line. The constant is the mean of the
        difference over those points. The density is compared at every grid
        point, and its mean and variance by the midpoint rule.

        Args:
            value: Discrete value function, shape `(n,)`.
            density: Discrete stationary density, shape `(n,)`.
            order_rate: Discrete order rate, shape `(n,)`.
            ergodic_constant: Discrete ergodic constant.
            points: Grid points, shape `(n,)`.
            spacing: Grid spacing $h$.
            deviations: Half-width of the compared interval, in standard
                deviations of the stationary law.

        Returns:
            The largest absolute errors of the value, the order rate, the
            ergodic constant, the mean, the variance and the density, by
            name.
        """
        x = points.to(torch.float64)
        m = density.to(torch.float64)
        inside = (x - self.mean).abs() < deviations * math.sqrt(self.variance)
        gap = (value.to(torch.float64) - self.value(x))[inside]
        mean = spacing * (x * m).sum()
        variance = spacing * ((x - mean) ** 2 * m).sum()
        return {
            "value": float((gap - gap.mean()).abs().max()),
            "order_rate": float(
                (order_rate.to(torch.float64) - self.order_rate(x))[inside].abs().max()
            ),
            "ergodic_constant": abs(float(ergodic_constant) - self.ergodic_constant),
            "mean": abs(float(mean) - self.mean),
            "variance": abs(float(variance) - self.variance),
            "density": float((m - self.density(x)).abs().max()),
        }


def ergodic_linear_quadratic_equilibrium(
    *,
    ordering_cost: float,
    deviation_cost: float,
    target: float,
    coupling_deviation_cost: float,
    mean_weight: float,
    demand: float,
    volatility: float,
) -> ErgodicLinearQuadraticEquilibrium:
    r"""Solve the ergodic mean-target linear-quadratic game on the whole line.

    The firm controls $dX = (q - D) dt + \sigma dW$ and pays
    $\tfrac{c}{2} q^2 + \tfrac{c_h}{2} (x - \bar x)^2
    + \tfrac{\kappa}{2} (x - \theta \bar m)^2$ per unit of time, with the
    mean $\bar m$ of the stationary density $m$. The ergodic HJB equation
    $\lambda - \nu u'' + D u' + (u')^2 / (2c) = \ell(x) + f(x, m)$, with
    $\nu = \sigma^2 / 2$, has the quadratic solution $u' = P x + s$, where
    matching the powers of $x$ gives

    $$
    P = \sqrt{c (c_h + \kappa)} , \qquad
    s = -c D - P \bar m .
    $$

    The optimal drift $-(P x + s) / c - D = -(P / c)(x - \bar m)$ is that of
    an Ornstein-Uhlenbeck process, whose stationary law is normal with
    mean $\bar m$ and variance $\Sigma = \nu c / P$. The mean must be that
    of the density in the coupling, which gives

    $$
    \bar m = \frac{c_h \bar x}{c_h + \kappa (1 - \theta)} , \qquad
    \lambda = \nu P + \frac{c D^2}{2} + \frac{c_h}{2} (\bar m - \bar x)^2
        + \frac{\kappa}{2} (1 - \theta)^2 \bar m^2 ,
    $$

    the long-run average of the running cost. This is the explicit
    solution of Bardi (2012) in one dimension. The mean does not depend on
    the demand, which the orders offset on average. The equilibrium exists
    and is unique when $c_h + \kappa > 0$ and $c_h + \kappa (1 - \theta)
    \ne 0$, since the coupling reads the density through its mean only.

    References:
        M. Bardi (2012). Explicit solutions of some linear-quadratic mean
        field games. *Networks and Heterogeneous Media*, 7(2), 243-261.

    Args:
        ordering_cost: Cost $c > 0$ of ordering.
        deviation_cost: Cost $c_h \ge 0$ of the Hamiltonian's deviation.
        target: Target $\bar x$ of the Hamiltonian.
        coupling_deviation_cost: Cost $\kappa \ge 0$ of the coupling, with
            $c_h + \kappa > 0$.
        mean_weight: Weight $\theta$ of the mean in the coupling target,
            with $c_h + \kappa (1 - \theta) \ne 0$.
        demand: Demand rate $D$.
        volatility: Volatility $\sigma$.

    Returns:
        The curvature $P$, the slope $s$, the mean, the variance and the
        ergodic constant.
    """
    c, h, kappa = ordering_cost, deviation_cost, coupling_deviation_cost
    diffusion = 0.5 * volatility * volatility
    curvature = math.sqrt(c * (h + kappa))
    mean = h * target / (h + kappa * (1.0 - mean_weight))
    return ErgodicLinearQuadraticEquilibrium(
        curvature=curvature,
        slope=-c * demand - curvature * mean,
        mean=mean,
        variance=diffusion * c / curvature,
        ergodic_constant=diffusion * curvature
        + 0.5 * c * demand * demand
        + 0.5 * h * (mean - target) ** 2
        + 0.5 * kappa * (1.0 - mean_weight) ** 2 * mean * mean,
        ordering_cost=c,
    )


def _bisect(function: Callable[[float], float], left: float, right: float) -> float:
    """Return a root of `function` in a cell at whose ends it changes sign.

    The cell is halved until its midpoint is one of its ends in floating
    point, about 50 times for a cell of width $10^{-3}$. A zero at the left
    end is returned as it is.
    """
    start = function(left)
    if start == 0.0:
        return left
    while True:
        middle = 0.5 * (left + right)
        if middle in (left, right):
            return middle
        value = function(middle)
        if value == 0.0:
            return middle
        if (value < 0.0) == (start < 0.0):
            left = middle
        else:
            right = middle


def saturating_target_equilibria(
    *,
    ordering_cost: float,
    deviation_cost: float,
    target: float,
    coupling_deviation_cost: float,
    amplitude: float,
    steepness: float,
    demand: float,
    volatility: float,
) -> list[ErgodicLinearQuadraticEquilibrium]:
    r"""Return every equilibrium of the ergodic game with a saturating mean target.

    The game of `ergodic_linear_quadratic_equilibrium` with the coupling
    cost $\tfrac{\kappa}{2} (x - \tau(\bar m))^2$, where the target
    $\tau(\bar m) = a \tanh(\gamma \bar m)$ saturates in the mean
    $\bar m$ of the stationary density. For a fixed target the running cost
    is $\tfrac{c_h + \kappa}{2} (x - z)^2$ up to a constant, with
    $z = (c_h \bar x + \kappa \tau) / (c_h + \kappa)$, so the control
    problem is that of the linear target and its stationary law is normal
    with mean $z$ and variance $\nu c / P$, $P = \sqrt{c (c_h + \kappa)}$.
    The mean of an equilibrium is therefore a root of

    $$
    (c_h + \kappa) \, \mu = c_h \bar x + \kappa \, a \tanh(\gamma \mu) ,
    $$

    the equation of the magnetisation of the Curie-Weiss model (Friedli and
    Velenik, 2017, Chapter 2). It has one root when
    $\kappa a \gamma \le c_h + \kappa$. Otherwise it has three for the
    targets $\bar x$ between the two folds of
    `saturating_target_folds`, where two roots merge, and one outside. The
    coupling reads the density through its mean only, so every root gives
    an equilibrium, with the ergodic constant
    $\nu P + \tfrac{c D^2}{2} + \tfrac{c_h}{2} (\mu - \bar x)^2
    + \tfrac{\kappa}{2} (\mu - \tau(\mu))^2$. Non-uniqueness through a
    nonlinear dependence on the mean is the mechanism of the examples of
    Bardi and Fischer (2019).

    The roots are bracketed by the sign changes of the equation on 4,000
    cells of the interval that holds them and refined by bisection down to
    rounding. Two roots within one cell show no sign change and are missed,
    so a target has to keep a distance of about $10^{-5}$ from a fold. The
    function needs no SciPy, since the documentation build, which does not
    install it, calls it for the continuation figure.

    References:
        S. Friedli and Y. Velenik (2017). *Statistical Mechanics of Lattice
        Systems: A Concrete Mathematical Introduction*. Cambridge
        University Press.

        M. Bardi and M. Fischer (2019). On non-uniqueness and uniqueness of
        solutions in finite-horizon mean field games. *ESAIM: Control,
        Optimisation and Calculus of Variations*, 25, 44.

    Args:
        ordering_cost: Cost $c > 0$ of ordering.
        deviation_cost: Cost $c_h > 0$ of the Hamiltonian's deviation.
        target: Target $\bar x$ of the Hamiltonian.
        coupling_deviation_cost: Cost $\kappa \ge 0$ of the coupling.
        amplitude: Largest target $a > 0$ of the coupling.
        steepness: Slope $\gamma > 0$ of the target at the mean zero, per
            unit of $a$.
        demand: Demand rate $D$.
        volatility: Volatility $\sigma$.

    Returns:
        The equilibria, one or three, in the order of their means.
    """
    c, h, kappa = ordering_cost, deviation_cost, coupling_deviation_cost
    diffusion = 0.5 * volatility * volatility
    curvature = math.sqrt(c * (h + kappa))

    def coupling_target(mean: float) -> float:
        return amplitude * math.tanh(steepness * mean)

    def equation(mean: float) -> float:
        return (h * target + kappa * coupling_target(mean)) / (h + kappa) - mean

    # Every root lies between the means of the two saturated targets.
    centre, radius = h * target / (h + kappa), kappa * amplitude / (h + kappa)
    cells = 4000
    nodes = [
        centre + radius * (2.0 * index / cells - 1.0) for index in range(cells + 1)
    ]
    values = [equation(node) for node in nodes]
    means = [
        _bisect(equation, left, right)
        for left, right, before, after in zip(
            nodes[:-1], nodes[1:], values[:-1], values[1:], strict=True
        )
        if before == 0.0 or before * after < 0.0
    ]
    return [
        ErgodicLinearQuadraticEquilibrium(
            curvature=curvature,
            slope=-c * demand - curvature * mean,
            mean=mean,
            variance=diffusion * c / curvature,
            ergodic_constant=diffusion * curvature
            + 0.5 * c * demand * demand
            + 0.5 * h * (mean - target) ** 2
            + 0.5 * kappa * (mean - coupling_target(mean)) ** 2,
            ordering_cost=c,
        )
        for mean in means
    ]


def saturating_target_folds(
    *,
    deviation_cost: float,
    coupling_deviation_cost: float,
    amplitude: float,
    steepness: float,
) -> tuple[float, float]:
    r"""Return the two targets at which equilibria of the saturating game merge.

    At a fold the equation of `saturating_target_equilibria` and its
    derivative in $\mu$ vanish together, which gives
    $\tanh^2(\gamma \mu) = 1 - (c_h + \kappa) / (\kappa a \gamma)$ and

    $$
    \bar x = \pm \frac{\kappa a \, t - (c_h + \kappa) \operatorname{artanh}(t)
        / \gamma}{c_h} ,
    \qquad t = \sqrt{1 - \frac{c_h + \kappa}{\kappa a \gamma}} .
    $$

    The game has three equilibria for the targets strictly between the
    two, and one outside.

    Args:
        deviation_cost: Cost $c_h > 0$ of the Hamiltonian's deviation.
        coupling_deviation_cost: Cost $\kappa > 0$ of the coupling.
        amplitude: Largest target $a > 0$ of the coupling.
        steepness: Slope $\gamma > 0$ of the target, with
            $\kappa a \gamma > c_h + \kappa$.

    Returns:
        The lower and the upper fold, symmetric about zero.
    """
    h, kappa = deviation_cost, coupling_deviation_cost
    saturation = math.sqrt(1.0 - (h + kappa) / (kappa * amplitude * steepness))
    fold = (
        kappa * amplitude * saturation
        - (h + kappa) * math.atanh(saturation) / steepness
    ) / h
    return -fold, fold


def saturating_target_at_mean(
    mean: float,
    *,
    deviation_cost: float,
    coupling_deviation_cost: float,
    amplitude: float,
    steepness: float,
) -> float:
    r"""Return the target whose saturating game has an equilibrium of a given mean.

    The equation of `saturating_target_equilibria` solved for the target,

    $$
    \bar x(\mu) = \frac{(c_h + \kappa) \, \mu
        - \kappa \, a \tanh(\gamma \mu)}{c_h} .
    $$

    Every mean belongs to one target, so the equilibria of all targets lie
    on the curve $\mu \mapsto \bar x(\mu)$. With three equilibria it
    decreases between the means of the two folds, which are the middle
    equilibria, and increases outside.

    Args:
        mean: Mean $\mu$ of the stationary density.
        deviation_cost: Cost $c_h > 0$ of the Hamiltonian's deviation.
        coupling_deviation_cost: Cost $\kappa \ge 0$ of the coupling.
        amplitude: Largest target $a > 0$ of the coupling.
        steepness: Slope $\gamma > 0$ of the target.

    Returns:
        The target $\bar x$ of the Hamiltonian.
    """
    h, kappa = deviation_cost, coupling_deviation_cost
    return ((h + kappa) * mean - kappa * amplitude * math.tanh(steepness * mean)) / h


def tridiagonal_system(
    *batch: int,
    size: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return a random tridiagonal system that is diagonally dominant by rows.

    The off-diagonals are uniform on $[-1, 1]$ and each diagonal entry exceeds
    the sum of the absolute off-diagonal entries of its row by at least one,
    which is the property that the monotone schemes of MeanFlux produce.

    Args:
        *batch: Batch shape of the system.
        size: Number of unknowns.
        device: Device of the returned tensors.
        dtype: Floating-point dtype of the returned tensors.
        seed: Seed of the random generator, for reproducible problems.

    Returns:
        `(lower, diagonal, upper, rhs)`, each of shape `(*batch, size)`, with
        `lower[..., 0]` and `upper[..., -1]` set to zero.
    """
    generator = torch.Generator().manual_seed(seed)
    shape = (*batch, size)
    lower = 2.0 * torch.rand(shape, generator=generator, dtype=torch.float64) - 1.0
    upper = 2.0 * torch.rand(shape, generator=generator, dtype=torch.float64) - 1.0
    lower[..., :1] = 0.0
    upper[..., -1:] = 0.0
    margin = 1.0 + torch.rand(shape, generator=generator, dtype=torch.float64)
    diagonal = lower.abs() + upper.abs() + margin
    rhs = torch.randn(shape, generator=generator, dtype=torch.float64)
    return tuple(  # type: ignore[return-value]
        tensor.to(device=device, dtype=dtype)
        for tensor in (lower, diagonal, upper, rhs)
    )


def upwind_coefficients(
    *batch: int,
    size: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return random drifts and diffusion coefficients for an upwind generator.

    Args:
        *batch: Batch shape of the coefficients.
        size: Number of grid points.
        device: Device of the returned tensors.
        dtype: Floating-point dtype of the returned tensors.
        seed: Seed of the random generator, for reproducible problems.

    Returns:
        `(upward_drift, downward_drift, diffusion)`. The drifts are uniform
        on $[0, 2]$ with shape `(*batch, size)`, and the diffusion is uniform
        on $[0.1, 1.1]$ with shape `(*batch, 1)`.
    """
    generator = torch.Generator().manual_seed(seed)
    shape = (*batch, size)
    upward = 2.0 * torch.rand(shape, generator=generator, dtype=torch.float64)
    downward = 2.0 * torch.rand(shape, generator=generator, dtype=torch.float64)
    diffusion = 0.1 + torch.rand((*batch, 1), generator=generator, dtype=torch.float64)
    return tuple(  # type: ignore[return-value]
        tensor.to(device=device, dtype=dtype)
        for tensor in (upward, downward, diffusion)
    )


def dense_tridiagonal(
    lower: torch.Tensor, diagonal: torch.Tensor, upper: torch.Tensor
) -> torch.Tensor:
    """Assemble the dense matrix of a batch of tridiagonal systems.

    Args:
        lower: Sub-diagonal, shape `(*batch, n)`, first entry ignored.
        diagonal: Diagonal, shape `(*batch, n)`.
        upper: Super-diagonal, shape `(*batch, n)`, last entry ignored.

    Returns:
        The matrices, shape `(*batch, n, n)`.
    """
    lower, diagonal, upper = torch.broadcast_tensors(lower, diagonal, upper)
    return (
        torch.diag_embed(diagonal)
        + torch.diag_embed(lower[..., 1:], offset=-1)
        + torch.diag_embed(upper[..., :-1], offset=1)
    )


def solve_dense(
    lower: torch.Tensor,
    diagonal: torch.Tensor,
    upper: torch.Tensor,
    rhs: torch.Tensor,
) -> torch.Tensor:
    """Solve tridiagonal systems with `torch.linalg.solve` on dense matrices.

    Args:
        lower: Sub-diagonal, shape `(*batch, n)`, first entry ignored.
        diagonal: Diagonal, shape `(*batch, n)`.
        upper: Super-diagonal, shape `(*batch, n)`, last entry ignored.
        rhs: Right-hand side, shape `(*batch, n)`.

    Returns:
        The solutions, with the broadcast shape of the inputs.
    """
    matrix = dense_tridiagonal(lower, diagonal, upper)
    batch = torch.broadcast_shapes(matrix.shape[:-2], rhs.shape[:-1])
    matrix = matrix.expand(*batch, *matrix.shape[-2:])
    rhs = rhs.expand(*batch, rhs.shape[-1])
    solution: torch.Tensor = torch.linalg.solve(matrix, rhs.unsqueeze(-1))
    return solution.squeeze(-1)


def solve_thomas(
    lower: torch.Tensor,
    diagonal: torch.Tensor,
    upper: torch.Tensor,
    rhs: torch.Tensor,
) -> torch.Tensor:
    """Solve tridiagonal systems with the Thomas algorithm.

    This is Gaussian elimination without pivoting specialised to three
    diagonals. It needs $O(n)$ work but $n$ sequential steps, each a Python
    iteration over the grid. It is vectorised over the batch only, which
    makes it a reference for accuracy and the baseline for the benchmarks.

    Args:
        lower: Sub-diagonal, shape `(*batch, n)`, first entry ignored.
        diagonal: Diagonal, shape `(*batch, n)`.
        upper: Super-diagonal, shape `(*batch, n)`, last entry ignored.
        rhs: Right-hand side, shape `(*batch, n)`.

    Returns:
        The solutions, with the broadcast shape of the inputs.
    """
    lower, diagonal, upper, rhs = torch.broadcast_tensors(lower, diagonal, upper, rhs)
    size = diagonal.shape[-1]
    upper_reduced = [upper[..., 0] / diagonal[..., 0]]
    rhs_reduced = [rhs[..., 0] / diagonal[..., 0]]
    for i in range(1, size):
        pivot = diagonal[..., i] - lower[..., i] * upper_reduced[-1]
        upper_reduced.append(upper[..., i] / pivot)
        rhs_reduced.append((rhs[..., i] - lower[..., i] * rhs_reduced[-1]) / pivot)
    solution = [rhs_reduced[-1]]
    for i in range(size - 2, -1, -1):
        solution.append(rhs_reduced[i] - upper_reduced[i] * solution[-1])
    return torch.stack(solution[::-1], dim=-1)


def upwind_matrix(
    upward_drift: torch.Tensor,
    downward_drift: torch.Tensor,
    diffusion: torch.Tensor,
    spacing: float,
) -> torch.Tensor:
    r"""Assemble the dense upwind generator of one diffusion, entry by entry.

    Each grid point $i$ sends the state up at the rate
    $b^\uparrow_i / h + \nu_i / h^2$ and down at the rate
    $b^\downarrow_i / h + \nu_i / h^2$, except across an end of the grid,
    and the diagonal entry makes the row sum to zero. The loop runs over the
    grid points in Python, so it shares no code with the vectorised routine.

    Args:
        upward_drift: Upward part of the drift, shape `(n,)`.
        downward_drift: Downward part of the drift, shape `(n,)`.
        diffusion: Diffusion coefficient, shape `(n,)`.
        spacing: Grid spacing.

    Returns:
        The generator, shape `(n, n)`, in float64.
    """
    size = upward_drift.shape[-1]
    matrix = torch.zeros(size, size, dtype=torch.float64)
    for i in range(size):
        noise = float(diffusion[i]) / spacing**2
        if i + 1 < size:
            matrix[i, i + 1] = float(upward_drift[i]) / spacing + noise
        if i > 0:
            matrix[i, i - 1] = float(downward_drift[i]) / spacing + noise
        matrix[i, i] = -matrix[i].sum()
    return matrix


def node_levels(supplier: Sequence[int | None]) -> list[int]:
    """Return the level of every node of a tree by walking up to the root.

    `SupplyNetwork` finds the levels by a breadth-first search from the root.
    This walks the chain of suppliers of each node instead.

    Args:
        supplier: Supplier of each node, `None` for the root.

    Returns:
        The distance of each node from the root.
    """
    levels = []
    for node in range(len(supplier)):
        level, current = 0, supplier[node]
        while current is not None:
            level, current = level + 1, supplier[current]
        levels.append(level)
    return levels


def looped_customer_sum(
    supplier: Sequence[int | None], values: torch.Tensor
) -> torch.Tensor:
    """Sum the values of the customers of every node, one node at a time.

    Args:
        supplier: Supplier of each node, `None` for the root.
        values: Per-node values of shape `(*batch, V)`.

    Returns:
        A tensor of the shape of `values` whose entry `v` is the sum of
        `values[..., w]` over the customers `w` of node `v`.
    """
    total = torch.zeros_like(values)
    for customer, supplier_node in enumerate(supplier):
        if supplier_node is not None:
            total[..., supplier_node] += values[..., customer]
    return total


def looped_supplier_values(
    supplier: Sequence[int | None], values: torch.Tensor
) -> torch.Tensor:
    """Read the value of the supplier of every node, one node at a time.

    Args:
        supplier: Supplier of each node, `None` for the root.
        values: Per-node values of shape `(*batch, V)`.

    Returns:
        A tensor of the shape of `values` whose entry `w` is
        `values[..., supplier[w]]`, and zero at the root.
    """
    read = torch.zeros_like(values)
    for customer, supplier_node in enumerate(supplier):
        if supplier_node is not None:
            read[..., customer] = values[..., supplier_node]
    return read


def sequential_network_solution(
    supplier: Sequence[int | None],
    solve_node: Callable[[int, torch.Tensor], tuple[torch.Tensor, ...]],
    *,
    population_weight: Sequence[float],
    spacing: float,
) -> list[tuple[torch.Tensor, ...]]:
    r"""Solve a network without rationing one node at a time, leaves first.

    A node is solved once all its customers are, and the orders of its
    customers, $\sum_{w \in C(v)} \kappa_w \, h \sum_i q^n_{w,i} m^{n+1}_{w,i}$
    at every time point $n < N_t$ (and $q^{N_t}$ with $m^{N_t}$ at the last
    one), are added to its demand by `solve_node`. The products are written
    as an elementwise sum, not as the matrix products of the package.

    Args:
        supplier: Supplier of each node, `None` for the root.
        solve_node: Takes a node and the orders of its customers, a path of
            shape `(Nt + 1,)`, and returns the value, the density and the
            order rate of that node, each of shape `(Nt + 1, Nx)`.
        population_weight: Mass $\kappa_w$ of every node.
        spacing: Grid spacing $h$.

    Returns:
        The value, the density and the order rate of every node.
    """
    levels = node_levels(supplier)
    solutions: dict[int, tuple[torch.Tensor, ...]] = {}
    for node in sorted(range(len(supplier)), key=lambda node: -levels[node]):
        orders: torch.Tensor | float = 0.0
        for customer, customer_supplier in enumerate(supplier):
            if customer_supplier == node:
                _, density, order_rate = solutions[customer]
                later = torch.cat([density[1:], density[-1:]])
                flow = spacing * (order_rate * later).sum(dim=-1)
                orders = orders + population_weight[customer] * flow
        solutions[node] = solve_node(node, torch.as_tensor(orders))
    return [solutions[node] for node in range(len(supplier))]


def newsvendor_stockout_probability(holding_cost: float, backlog_cost: float) -> float:
    r"""Return the stationary stockout probability of the order-rate game.

    With the running cost $\ell(x) = h x^+ + b x^-$ and no coupling cost,
    the derivative $w = u'$ of the relative value of the ergodic system
    solves $-\nu w'' + \partial_p H_0(w) \, w' = \ell'(x)$. The left-hand
    side integrates to zero against the stationary density $m$, because
    $m$ solves the adjoint equation
    $-\nu m'' - (m \, \partial_p H_0(u'))' = 0$. Hence
    $\int \ell' \, m \, dx = h \, P(X > 0) - b \, P(X < 0) = 0$, and

    $$
    P(X < 0) = \frac{h}{h + b} ,
    $$

    whatever the demand, the fill factor, the volatility and the ordering
    cost. This is the critical ratio of the newsvendor model (Arrow, Harris
    and Marschak, 1951), in which a firm is in stock with probability
    $b / (h + b)$. The identity holds on the real line. On a grid the
    reflecting ends and the scheme leave an error that the tests bound.

    Args:
        holding_cost: Holding cost $h > 0$.
        backlog_cost: Backlog cost $b > 0$.

    Returns:
        The stockout probability $h / (h + b)$.

    References:
        K. J. Arrow, T. Harris and J. Marschak (1951). Optimal inventory
        policy. *Econometrica*, 19(3), 250-272.
    """
    return holding_cost / (holding_cost + backlog_cost)


def stationary_network_couplings(
    supplier: Sequence[int | None],
    *,
    holding_cost: Sequence[float],
    backlog_cost: Sequence[float],
    demand: Sequence[float],
    fill_factor: Sequence[float],
    population_weight: Sequence[float],
    rationing: bool = True,
) -> tuple[list[float], list[float], list[float]]:
    r"""Return the stockouts, fill factors and demands of a stationary network.

    The closed form of the couplings of the ergodic network of order-rate
    games without a coupling cost, on the real line. The stockout
    probability of every node is `newsvendor_stockout_probability`, so the
    fill factor of a node $w$ with supplier $s(w)$ is
    $\varphi_w = \varphi^0_w (1 - \pi_{s(w)})$ with rationing, and
    $\varphi^0_w$ at the root and without rationing. In the stationary
    regime the mean inventory does not move, so the filled orders of a firm
    balance its demand, $\varphi_w \int q_w m_w \, dx = D_w$, and the demand
    of a node is

    $$
    D_v = d_v + \sum_{w \in C(v)} \kappa_w \, \frac{D_w}{\varphi_w} ,
    $$

    computed here from the leaves to the root, one node at a time.

    Args:
        supplier: Supplier of each node, `None` for the root.
        holding_cost: Holding cost $h_v$ of every node.
        backlog_cost: Backlog cost $b_v$ of every node.
        demand: Exogenous demand $d_v$ of every node.
        fill_factor: Exogenous fill factor $\varphi^0_v$ of every node.
        population_weight: Mass $\kappa_v$ of every node.
        rationing: Whether the stockouts of a supplier lower the fill factor
            of its customers.

    Returns:
        The stockout probability, the fill factor and the demand of every
        node.
    """
    count = len(supplier)
    stockout = [
        newsvendor_stockout_probability(holding_cost[node], backlog_cost[node])
        for node in range(count)
    ]
    fill = list(fill_factor)
    if rationing:
        for node, node_supplier in enumerate(supplier):
            if node_supplier is not None:
                fill[node] = fill_factor[node] * (1.0 - stockout[node_supplier])
    levels = node_levels(supplier)
    total = list(demand)
    for node in sorted(range(count), key=lambda node: -levels[node]):
        node_supplier = supplier[node]
        if node_supplier is not None:
            total[node_supplier] += population_weight[node] * total[node] / fill[node]
    return stockout, fill, total


@dataclass(frozen=True)
class FirmSimulation:
    r"""Sample means of simulated firms at the time points of a time grid.

    Each attribute has shape `(num_replications, V, Nt + 1)`. An entry is a
    mean over the firms of one node in one replication at the time point
    $t_n$. The replications are independent, so the spread of an attribute
    along its first dimension gives the standard error of its mean. The
    firms of one replication are not independent, because they interact
    through their empirical means.

    Attributes:
        stockout_probability: Fraction of the firms with $X \le 0$.
        expected_backlog: Mean of the backlog $X^-$.
        expected_order_rate: Mean of the order rate $q$.
    """

    stockout_probability: torch.Tensor
    expected_backlog: torch.Tensor
    expected_order_rate: torch.Tensor


def simulate_firms(
    order_rate: torch.Tensor,
    initial_density: torch.Tensor,
    *,
    supplier: Sequence[int | None],
    lower: float,
    spacing: float,
    step_size: float,
    demand: torch.Tensor,
    volatility: torch.Tensor,
    fill_factor: torch.Tensor,
    population_weight: torch.Tensor,
    rationing: bool,
    num_firms: int,
    num_replications: int,
    substeps: int,
    generator: torch.Generator,
) -> FirmSimulation:
    r"""Simulate finitely many interacting firms at every node of a network.

    Node $v$ holds $N$ firms. Firm $i$ orders at the rate
    $q^{v,i}_t = q_v(t, X^{v,i}_t)$, a feedback given on the grid, and its
    inventory follows

    $$
    dX^{v,i}_t = \big( \varphi^0_v(t) \, B^{v,i}_t \, q^{v,i}_t
    - D^N_v(t) \big) \, dt + \sigma_v \, dW^{v,i}_t , \qquad
    D^N_v(t) = d_v(t) + \sum_{w \in C(v)} \frac{\kappa_w}{N}
    \sum_{j=1}^{N} q^{w,j}_t ,
    $$

    with independent Brownian motions $W^{v,i}$. The demand of a firm is
    the given demand $d_v$ plus the orders of the firms at the customer
    nodes, shared equally among the firms of $v$. With rationing, $B^{v,i}$
    is 1 when a firm drawn uniformly from the $N$ firms at the supplier of
    $v$ holds stock, $X > 0$, and 0 otherwise, with a new draw at every
    step. At the root and without rationing $B = 1$. This is the random
    matching behind the fill factor $1 - \pi_{s(v)}$ of the network game,
    and no density enters the simulation. When the feedback is that of the
    mean field game, the system is the game of $N$ firms that play the
    equilibrium strategy (Huang, Malhamé and Caines, 2006). For Lipschitz
    interactions the empirical measures of such a system converge to the
    mean field limit as $N$ grows (Sznitman, 1991), at the rate $N^{-1/2}$.
    The matching reads an indicator, which that theory does not cover.
    Bossy and Talay (1996) prove the same rate for a system whose
    interaction kernel is the Heaviside function. For the system here the
    limit and the rate are what the tests of `GaussSeidelSolver` check.

    The scheme is Euler-Maruyama (Kloeden and Platen, 1992) with `substeps`
    steps per time step of the time grid. The feedback is the bilinear
    interpolant of `order_rate`, linear in time between two time points and
    in the inventory between two grid points, and constant beyond the first
    and the last grid point. The given demand and fill factor are linear in
    time between two time points. The initial inventories are drawn from
    the density that is constant on each cell $[x_i - h/2, x_i + h/2]$. The
    firms move on the real line, without the reflecting ends of the
    finite-difference scheme, so the grid has to contain the density. The
    bias of an expectation is of first order in the step (Talay and Tubaro,
    1990), the variance that the matching adds to an inventory included.

    Args:
        order_rate: Feedback $q_v(t_n, x_i)$, shape `(V, Nt + 1, Nx)`.
        initial_density: Density of the initial inventory at the grid
            points, shape `(V, Nx)` or `(Nx,)`.
        supplier: Supplier of each node, `None` for the root.
        lower: First grid point $x_0$.
        spacing: Grid spacing $h$.
        step_size: Time step $\Delta t$ of the time grid.
        demand: Given demand $d_v$, shape `(V, 1)` or `(V, Nt + 1)`.
        volatility: Volatility $\sigma_v$, shape `(V,)` or a scalar tensor.
        fill_factor: Given fill factor $\varphi^0_v$, a path like `demand`.
        population_weight: Mass $\kappa_v$ of the firms at each node per
            unit mass at its supplier, shape `(V,)` or a scalar tensor.
        rationing: Whether a firm is served only by a supplier in stock.
        num_firms: Number of firms $N$ at every node.
        num_replications: Number of independent copies of the system.
        substeps: Number of Euler-Maruyama steps per time step.
        generator: Source of all randomness, on the device of `order_rate`.

    Returns:
        The sample means of every replication, in the dtype and on the
        device of `order_rate`.

    References:
        M. Huang, R. P. Malhamé and P. E. Caines (2006). Large population
        stochastic dynamic games. *Communications in Information and
        Systems*, 6(3), 221-252.

        A.-S. Sznitman (1991). Topics in propagation of chaos. In *École
        d'Été de Probabilités de Saint-Flour XIX*, Lecture Notes in
        Mathematics 1464, Springer, 165-251.

        M. Bossy and D. Talay (1996). Convergence rate for the approximation
        of the limit law of weakly interacting particles: application to the
        Burgers equation. *Annals of Applied Probability*, 6(3), 818-861.

        P. E. Kloeden and E. Platen (1992). *Numerical Solution of
        Stochastic Differential Equations*. Springer.

        D. Talay and L. Tubaro (1990). Expansion of the global error for
        numerical schemes solving stochastic differential equations.
        *Stochastic Analysis and Applications*, 8(4), 483-509.
    """
    dtype, device = order_rate.dtype, order_rate.device
    count, num_points, size = order_rate.shape
    shape = (num_replications, count, num_firms)
    customers = [node for node, above in enumerate(supplier) if above is not None]
    customer_index = torch.tensor(customers, dtype=torch.int64, device=device)
    supplier_index = torch.tensor(
        [supplier[node] for node in customers], dtype=torch.int64, device=device
    )
    # The root is matched with itself and always served.
    partner_node = torch.tensor(
        [node if above is None else above for node, above in enumerate(supplier)],
        device=device,
    )
    unrationed = torch.tensor(
        [above is None for above in supplier], device=device
    ).unsqueeze(-1)

    cells = torch.multinomial(
        initial_density.expand(count, size).repeat(num_replications, 1),
        num_firms,
        replacement=True,
        generator=generator,
    ).view(shape)
    within = torch.rand(shape, dtype=dtype, device=device, generator=generator)
    state = lower + spacing * (cells + within - 0.5)

    step = step_size / substeps
    deviation = (volatility * math.sqrt(step)).expand(count).unsqueeze(-1)
    weight = population_weight.expand(count)
    demand = demand.expand(count, num_points)
    fill_factor = fill_factor.expand(count, num_points)
    means: list[tuple[torch.Tensor, ...]] = []
    for index in range(num_points - 1):
        for substep in range(substeps):
            fraction = substep / substeps
            feedback = torch.lerp(
                order_rate[:, index], order_rate[:, index + 1], fraction
            )
            rate = _interpolate(feedback, state, lower=lower, spacing=spacing)
            if substep == 0:
                means.append(_sample_means(state, rate))
            orders = weight * rate.mean(dim=-1)
            total = torch.lerp(demand[:, index], demand[:, index + 1], fraction)
            total = total + torch.zeros_like(orders).index_add(
                -1, supplier_index, orders.index_select(-1, customer_index)
            )
            filled = torch.lerp(
                fill_factor[:, index], fill_factor[:, index + 1], fraction
            ).unsqueeze(-1)
            if rationing:
                partner = torch.randint(
                    num_firms, shape, device=device, generator=generator
                )
                in_stock = state.index_select(-2, partner_node).gather(-1, partner) > 0
                filled = filled * (in_stock | unrationed)
            noise = torch.randn(shape, dtype=dtype, device=device, generator=generator)
            drift = filled * rate - total.unsqueeze(-1)
            state = state + drift * step + deviation * noise
    rate = _interpolate(order_rate[:, -1], state, lower=lower, spacing=spacing)
    means.append(_sample_means(state, rate))
    stockout, backlog, mean_rate = (
        torch.stack(parts, dim=-1) for parts in zip(*means, strict=True)
    )
    return FirmSimulation(
        stockout_probability=stockout,
        expected_backlog=backlog,
        expected_order_rate=mean_rate,
    )


def _interpolate(
    values: torch.Tensor, points: torch.Tensor, *, lower: float, spacing: float
) -> torch.Tensor:
    """Evaluate grid functions between the grid points by linear interpolation.

    Args:
        values: Grid functions of the nodes, shape `(V, Nx)`.
        points: Points of evaluation, shape `(*batch, V, N)`.
        lower: First grid point.
        spacing: Grid spacing.

    Returns:
        The interpolant at the points, constant beyond the first and the
        last grid point, of the shape of `points`.
    """
    size = values.shape[-1]
    position = ((points - lower) / spacing).clamp(0.0, size - 1.0)
    left = position.floor().clamp(max=size - 2.0)
    index = left.to(torch.int64)
    table = values.expand(*points.shape[:-1], size)
    return torch.lerp(
        table.gather(-1, index), table.gather(-1, index + 1), position - left
    )


def _sample_means(state: torch.Tensor, rate: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Return the stockout fraction, the mean backlog and the mean order rate.

    Args:
        state: Inventories of the firms, shape `(*batch, V, N)`.
        rate: Their order rates, of the same shape.

    Returns:
        The three means over the firms, each of shape `(*batch, V)`.
    """
    return (
        (state <= 0).to(state.dtype).mean(dim=-1),
        state.clamp(max=0.0).neg().mean(dim=-1),
        rate.mean(dim=-1),
    )
