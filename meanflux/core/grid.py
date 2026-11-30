r"""Uniform grids for the state and the time variable.

The finite-difference schemes in MeanFlux discretise the state $x$ on a
bounded interval and the time $t$ on $[0, T]$, both with uniform spacing, as
in the scheme of Achdou and Capuzzo-Dolcetta (2010).

A grid describes geometry only. It stores Python numbers and no tensor, so
it has no device and no dtype that could disagree with those of the model
parameters, it compares by value, and it can be used as a dictionary key.
The grid points are built on demand by `Grid.points` and `TimeGrid.times`,
which take `dtype` and `device` like the factory functions of PyTorch.

References:
    Y. Achdou and I. Capuzzo-Dolcetta (2010). Mean field games: numerical
    methods. *SIAM Journal on Numerical Analysis*, 48(3), 1136-1162.
"""

import math
from dataclasses import dataclass

import torch

__all__ = ["Grid", "TimeGrid"]


@dataclass(frozen=True)
class Grid:
    r"""Uniform grid on a bounded interval of the state variable.

    The grid has $N_x$ points

    $$
    x_i = x_{\min} + i \, h , \qquad
    h = \frac{x_{\max} - x_{\min}}{N_x - 1} , \qquad
    i = 0, \dots, N_x - 1 ,
    $$

    so both ends of the interval are grid points.

    Attributes:
        lower: Left end $x_{\min}$ of the interval.
        upper: Right end $x_{\max}$ of the interval.
        size: Number of grid points $N_x$, at least 2.

    Raises:
        TypeError: If `lower` or `upper` is not a Python real number, or
            `size` is not a Python integer.
        ValueError: If a bound is not finite, `lower >= upper`, or
            `size < 2`.

    Example:
        >>> import torch
        >>> from meanflux import Grid
        >>> grid = Grid(lower=-1.0, upper=1.0, size=5)
        >>> grid.spacing
        0.5
        >>> grid.points(dtype=torch.float64)
        tensor([-1.0000, -0.5000,  0.0000,  0.5000,  1.0000], dtype=torch.float64)
    """

    lower: float
    upper: float
    size: int

    def __post_init__(self) -> None:
        """Validate the fields and store the bounds as floats."""
        lower = _finite_float(self.lower, "lower")
        upper = _finite_float(self.upper, "upper")
        if lower >= upper:
            raise ValueError(f"Expected lower < upper, got {lower} and {upper}.")
        _validate_count(self.size, "size", minimum=2)
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    @property
    def spacing(self) -> float:
        """Distance $h$ between two neighbouring grid points."""
        return (self.upper - self.lower) / (self.size - 1)

    def points(
        self,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        r"""Return the grid points as a tensor.

        Args:
            dtype: Floating-point dtype of the result. Defaults to the
                default dtype of PyTorch.
            device: Device of the result. Defaults to the default device of
                PyTorch.

        Returns:
            The points $x_0, \dots, x_{N_x - 1}$, shape `(size,)`. The first
            and the last entry equal `lower` and `upper` exactly.
        """
        return torch.linspace(
            self.lower, self.upper, self.size, dtype=dtype, device=device
        )


@dataclass(frozen=True)
class TimeGrid:
    r"""Uniform grid on the time interval $[0, T]$.

    The grid has $N_t$ steps of size $\Delta t = T / N_t$ and the
    $N_t + 1$ time points $t_n = n \, \Delta t$ for $n = 0, \dots, N_t$.

    Attributes:
        horizon: Final time $T$.
        steps: Number of time steps $N_t$, at least 1.

    Raises:
        TypeError: If `horizon` is not a Python real number, or `steps` is
            not a Python integer.
        ValueError: If `horizon` is not finite or not positive, or
            `steps < 1`.

    Example:
        >>> from meanflux import TimeGrid
        >>> time_grid = TimeGrid(horizon=2.0, steps=4)
        >>> time_grid.step_size
        0.5
        >>> time_grid.size
        5
        >>> time_grid.times()
        tensor([0.0000, 0.5000, 1.0000, 1.5000, 2.0000])
    """

    horizon: float
    steps: int

    def __post_init__(self) -> None:
        """Validate the fields and store the horizon as a float."""
        horizon = _finite_float(self.horizon, "horizon")
        if horizon <= 0.0:
            raise ValueError(f"Expected horizon > 0, got {horizon}.")
        _validate_count(self.steps, "steps", minimum=1)
        object.__setattr__(self, "horizon", horizon)

    @property
    def step_size(self) -> float:
        r"""Length $\Delta t$ of one time step."""
        return self.horizon / self.steps

    @property
    def size(self) -> int:
        """Number of time points, $N_t + 1$."""
        return self.steps + 1

    def times(
        self,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        r"""Return the time points as a tensor.

        Args:
            dtype: Floating-point dtype of the result. Defaults to the
                default dtype of PyTorch.
            device: Device of the result. Defaults to the default device of
                PyTorch.

        Returns:
            The times $t_0, \dots, t_{N_t}$, shape `(steps + 1,)`. The first
            and the last entry equal 0 and `horizon` exactly.
        """
        return torch.linspace(0.0, self.horizon, self.size, dtype=dtype, device=device)


def _finite_float(value: object, name: str) -> float:
    """Return `value` as a float, rejecting anything but a finite real number.

    Tensors are rejected on purpose. Reading a number out of a tensor would
    synchronise the device with the host.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"Expected {name} to be a Python real number, got {type(value).__name__}."
        )
    if not math.isfinite(value):
        raise ValueError(f"Expected {name} to be finite, got {value}.")
    return float(value)


def _validate_count(value: object, name: str, *, minimum: int) -> None:
    """Check that `value` is a Python integer of at least `minimum`."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"Expected {name} to be a Python integer, got {type(value).__name__}."
        )
    if value < minimum:
        raise ValueError(f"Expected {name} >= {minimum}, got {value}.")
