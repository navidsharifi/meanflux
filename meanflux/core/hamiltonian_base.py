r"""Base class of the Hamiltonians of the inventory control problem.

A firm at a node of the supply network controls its order rate $q$, and its
inventory moves as

$$
dX_t = (\varphi \, q_t - D) \, dt + \sigma \, dW_t ,
$$

where $D$ is the demand rate the node faces and $\varphi \in [0, 1]$ the
fill factor of its supplier, the fraction of orders that the supplier can
fill. With a cost $L(q)$ of ordering, a set $Q$ of admissible order rates
and a running cost $\ell(x)$ of holding stock or a backlog, the Hamiltonian
is the Legendre transform

$$
H(x, p) = \sup_{q \in Q} \big\{ -(\varphi \, q - D) \, p - L(q) \big\} - \ell(x)
= H_0(p) - \ell(x) ,
$$

which is separable in the state $x$ and the momentum $p$. The optimal
drift of the state is $-\partial_p H$.

The finite-difference scheme (Achdou and Capuzzo-Dolcetta, 2010) replaces
$H_0(\partial_x u)$ by a monotone numerical Hamiltonian of the one-sided
differences $q_1 = D^+ u$ and $q_2 = D^- u$. MeanFlux uses the flux
splitting of Engquist and Osher (1980). With the nonincreasing part

$$
H_\downarrow(p) = \int_0^p \min\big(\partial_p H_0(s), 0\big) \, ds ,
$$

the numerical Hamiltonian is

$$
g(q_1, q_2) = H_\downarrow(q_1) + H_0(q_2) - H_\downarrow(q_2) .
$$

It is consistent, $g(p, p) = H_0(p)$, nonincreasing in $q_1$,
nondecreasing in $q_2$, and continuously differentiable when $H_0$ is,
which are the conditions of Achdou and Capuzzo-Dolcetta. Its partial
derivatives are the drifts of `meanflux.numerics.upwind_generator`,

$$
b^\uparrow = -\partial_{q_1} g = \big(-\partial_p H_0(q_1)\big)^+ , \qquad
b^\downarrow = \partial_{q_2} g = \big(\partial_p H_0(q_2)\big)^+ ,
$$

the positive part of the optimal drift at the forward difference and its
negative part at the backward difference. Unlike a split of $H_0$ term by
term, the drift of the orders and that of the demand are netted before the
split, so the scheme adds the numerical diffusion
$\tfrac{h}{2} |\varphi q - D|$ rather than $\tfrac{h}{2} (\varphi q + D)$.

The running cost needs no upwinding. The scheme reads grid point $x_i$ as
the cell $[x_i - h/2, x_i + h/2]$ (see `meanflux.numerics.operators`), and
`Hamiltonian.running_cost` returns the exact average of $\ell$ over each
cell, so a kink of $\ell$ at zero is integrated correctly whether or not
zero is a grid point.

Coefficients of a Hamiltonian are given per node, with shape `(*batch, V)`
or as scalars, and so are the demand and the fill factor. They broadcast
against grid functions of shape `(*batch, V, n)`, the last dimension being
the grid.

References:
    Y. Achdou and I. Capuzzo-Dolcetta (2010). Mean field games: numerical
    methods. *SIAM Journal on Numerical Analysis*, 48(3), 1136-1162.

    B. Engquist and S. Osher (1980). Stable and entropy satisfying
    approximations for transonic flow calculations. *Mathematics of
    Computation*, 34(149), 45-75.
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
from meanflux.core._kinks import negative_part, positive_part
from meanflux.core.grid import Grid

__all__ = ["Hamiltonian"]

_Prepared = tuple[torch.Tensor | float, ...]


def _per_node(value: torch.Tensor | float) -> torch.Tensor | float:
    """Give a per-node tensor a trailing grid dimension of size one."""
    return value.unsqueeze(-1) if isinstance(value, torch.Tensor) else value


class Hamiltonian(nn.Module, ABC):
    r"""Hamiltonian $H(x, p) = H_0(p) - \ell(x)$ of the inventory control problem.

    A subclass fixes the ordering cost, the admissible order rates and the
    running cost. It stores its coefficients with
    `_register_coefficient` and implements seven protected methods that
    hold the mathematics only. `_prepare` computes the per-node quantities
    of one call once, and the other methods receive them. The public
    methods cast the inputs, compute in the `meanflux.core.working_dtype`
    of the inputs and the coefficients, and return the promoted dtype of
    both.

    Call an instance as `hamiltonian(points, momentum, demand)`, which runs
    `forward`.
    """

    def forward(
        self,
        points: torch.Tensor,
        momentum: torch.Tensor,
        demand: torch.Tensor | float,
        fill_factor: torch.Tensor | float = 1.0,
    ) -> torch.Tensor:
        r"""Evaluate the Hamiltonian $H(x, p) = H_0(p) - \ell(x)$.

        Args:
            points: States $x$, broadcastable against `momentum`, for example
                `Grid.points`.
            momentum: Momenta $p$, shape `(*batch, V, n)`.
            demand: Demand rate $D \ge 0$ per node, shape `(*batch, V)`.
            fill_factor: Fill factor $\varphi \in [0, 1]$ per node, shape
                `(*batch, V)`. Defaults to 1, no rationing.

        Returns:
            $H(x, p)$, with the broadcast shape of the inputs.
        """
        work, result = self._dtypes(points, momentum, demand, fill_factor)
        prepared = self._prepare(*self._node_inputs(demand, fill_factor, work=work))
        value = self._momentum_part(momentum.to(work), prepared)
        return (value - self._cost(points.to(work))).to(result)

    def momentum_derivative(
        self,
        momentum: torch.Tensor,
        demand: torch.Tensor | float,
        fill_factor: torch.Tensor | float = 1.0,
    ) -> torch.Tensor:
        r"""Return $\partial_p H$, the negative of the optimal drift.

        Args:
            momentum: Momenta $p$, shape `(*batch, V, n)`.
            demand: Demand rate $D \ge 0$ per node, shape `(*batch, V)`.
            fill_factor: Fill factor $\varphi$ per node, shape `(*batch, V)`.

        Returns:
            $\partial_p H(x, p)$, which does not depend on $x$.
        """
        work, result = self._dtypes(momentum, demand, fill_factor)
        prepared = self._prepare(*self._node_inputs(demand, fill_factor, work=work))
        return self._slope(momentum.to(work), prepared).to(result)

    def order_rate(
        self, momentum: torch.Tensor, fill_factor: torch.Tensor | float = 1.0
    ) -> torch.Tensor:
        r"""Return the optimal order rate $q^*(p)$, the maximiser in $H$.

        Args:
            momentum: Momenta $p$, shape `(*batch, V, n)`.
            fill_factor: Fill factor $\varphi$ per node, shape `(*batch, V)`.

        Returns:
            The order rate, with the broadcast shape of the inputs.
        """
        work, result = self._dtypes(momentum, fill_factor)
        prepared = self._prepare(*self._node_inputs(0.0, fill_factor, work=work))
        return self._order_rate(momentum.to(work), prepared).to(result)

    def running_cost(self, grid: Grid) -> torch.Tensor:
        r"""Return the average of the running cost $\ell$ over each cell.

        Cell $i$ is $[x_i - h/2, x_i + h/2]$, the reading under which the
        upwind scheme conserves mass. The averages are exact, so a kink of
        $\ell$ inside a cell is integrated correctly.

        Args:
            grid: Grid of the state.

        Returns:
            The averages, shape `(*batch, V, n)` with the batch shape of the
            coefficients, on their device and in their dtype.
        """
        work, result = self._dtypes()
        points = grid.points(dtype=work, device=self._device())
        return self._cell_cost(points, grid.spacing).to(result)

    def numerical_hamiltonian(
        self,
        forward_difference: torch.Tensor,
        backward_difference: torch.Tensor,
        demand: torch.Tensor | float,
        fill_factor: torch.Tensor | float = 1.0,
    ) -> torch.Tensor:
        r"""Return the Engquist-Osher numerical Hamiltonian $g(q_1, q_2)$ of $H_0$.

        The discrete HJB equation at grid point $i$ uses $g_i - \bar\ell_i$,
        with the cell averages $\bar\ell_i$ of `running_cost`.

        Args:
            forward_difference: $q_1 = D^+ u$, shape `(*batch, V, n)`, for
                example from `meanflux.numerics.one_sided_differences`.
            backward_difference: $q_2 = D^- u$, of the same shape.
            demand: Demand rate $D \ge 0$ per node, shape `(*batch, V)`.
            fill_factor: Fill factor $\varphi$ per node, shape `(*batch, V)`.

        Returns:
            $g(q_1, q_2)$, with the broadcast shape of the inputs.
        """
        forward, backward, prepared, result = self._upwind_inputs(
            forward_difference, backward_difference, demand, fill_factor
        )
        value = self._engquist_osher(
            forward,
            backward,
            self._slope(forward, prepared),
            self._slope(backward, prepared),
            prepared,
        )
        return value.to(result)

    def upwind_drifts(
        self,
        forward_difference: torch.Tensor,
        backward_difference: torch.Tensor,
        demand: torch.Tensor | float,
        fill_factor: torch.Tensor | float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Return the drifts $(b^\uparrow, b^\downarrow)$ of the linearised scheme.

        They are $-\partial_{q_1} g$ and $\partial_{q_2} g$, both
        nonnegative, in the order of `meanflux.numerics.upwind_generator`.

        Args:
            forward_difference: $q_1 = D^+ u$, shape `(*batch, V, n)`.
            backward_difference: $q_2 = D^- u$, of the same shape.
            demand: Demand rate $D \ge 0$ per node, shape `(*batch, V)`.
            fill_factor: Fill factor $\varphi$ per node, shape `(*batch, V)`.

        Returns:
            The pair `(upward_drift, downward_drift)`.
        """
        forward, backward, prepared, result = self._upwind_inputs(
            forward_difference, backward_difference, demand, fill_factor
        )
        upward = negative_part(self._slope(forward, prepared))
        downward = positive_part(self._slope(backward, prepared))
        return upward.to(result), downward.to(result)

    def numerical_hamiltonian_and_drifts(
        self,
        forward_difference: torch.Tensor,
        backward_difference: torch.Tensor,
        demand: torch.Tensor | float,
        fill_factor: torch.Tensor | float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""Return $g(q_1, q_2)$ and the drifts $b^\uparrow, b^\downarrow$ in one call.

        A Newton iteration of the HJB step needs the numerical Hamiltonian
        and its partial derivatives at the same differences. This method
        prepares the per-node quantities once and evaluates each slope
        $\partial_p H_0(q_1)$ and $\partial_p H_0(q_2)$ once, so it launches
        fewer operations than `numerical_hamiltonian` and `upwind_drifts`
        together, and returns the same values.

        Args:
            forward_difference: $q_1 = D^+ u$, shape `(*batch, V, n)`.
            backward_difference: $q_2 = D^- u$, of the same shape.
            demand: Demand rate $D \ge 0$ per node, shape `(*batch, V)`.
            fill_factor: Fill factor $\varphi$ per node, shape `(*batch, V)`.

        Returns:
            The triple `(numerical_hamiltonian, upward_drift, downward_drift)`.

        Example:
            At equal differences $g$ is $H_0$, and the drift of the
            orders, $\varphi q^* = 1$, nets against a demand of 2.

            >>> import torch
            >>> from meanflux import OrderRateHamiltonian
            >>> hamiltonian = OrderRateHamiltonian(1.0, 0.1, 1.0)
            >>> momentum = torch.full((1, 3), -1.0)
            >>> value, upward, downward = hamiltonian.numerical_hamiltonian_and_drifts(
            ...     momentum, momentum, torch.tensor([2.0])
            ... )
            >>> value
            tensor([[-1.5000, -1.5000, -1.5000]])
            >>> upward, downward
            (tensor([[0., 0., 0.]]), tensor([[1., 1., 1.]]))
        """
        forward, backward, prepared, result = self._upwind_inputs(
            forward_difference, backward_difference, demand, fill_factor
        )
        slope_forward = self._slope(forward, prepared)
        slope_backward = self._slope(backward, prepared)
        value = self._engquist_osher(
            forward, backward, slope_forward, slope_backward, prepared
        )
        return (
            value.to(result),
            negative_part(slope_forward).to(result),
            positive_part(slope_backward).to(result),
        )

    def _upwind_inputs(
        self,
        forward_difference: torch.Tensor,
        backward_difference: torch.Tensor,
        demand: torch.Tensor | float,
        fill_factor: torch.Tensor | float,
    ) -> tuple[torch.Tensor, torch.Tensor, _Prepared, torch.dtype]:
        """Cast the differences, prepare the per-node quantities once.

        Returns the differences in the working dtype, the prepared
        quantities and the dtype of the results.
        """
        work, result = self._dtypes(
            forward_difference, backward_difference, demand, fill_factor
        )
        prepared = self._prepare(*self._node_inputs(demand, fill_factor, work=work))
        forward, backward = forward_difference.to(work), backward_difference.to(work)
        return forward, backward, prepared, result

    def _engquist_osher(
        self,
        forward: torch.Tensor,
        backward: torch.Tensor,
        slope_forward: torch.Tensor,
        slope_backward: torch.Tensor,
        prepared: _Prepared,
    ) -> torch.Tensor:
        """Return the numerical Hamiltonian, given the slopes at both differences."""
        return (
            self._decreasing_part(forward, slope_forward, prepared)
            + self._momentum_part(backward, prepared)
            - self._decreasing_part(backward, slope_backward, prepared)
        )

    @abstractmethod
    def _prepare(
        self, demand: torch.Tensor | float, fill: torch.Tensor | float
    ) -> _Prepared:
        """Return the per-node quantities of one call, from the demand and the fill.

        Both arrive in the working dtype with a trailing grid dimension. The
        other hooks receive the result as `prepared`.
        """

    @abstractmethod
    def _momentum_part(
        self, momentum: torch.Tensor, prepared: _Prepared
    ) -> torch.Tensor:
        r"""Return $H_0(p)$ for a momentum already in the working dtype."""

    @abstractmethod
    def _slope(self, momentum: torch.Tensor, prepared: _Prepared) -> torch.Tensor:
        r"""Return $\partial_p H_0(p)$."""

    @abstractmethod
    def _decreasing_part(
        self,
        momentum: torch.Tensor,
        slope: torch.Tensor,
        prepared: _Prepared,
    ) -> torch.Tensor:
        r"""Return an antiderivative of $\min(\partial_p H_0, 0)$ in $p$.

        `slope` is $\partial_p H_0$ at `momentum`, from `_slope`, so that a
        formula in the slope need not compute it again. Any constant may be
        added, since it cancels in $g$.
        """

    @abstractmethod
    def _order_rate(self, momentum: torch.Tensor, prepared: _Prepared) -> torch.Tensor:
        r"""Return the maximiser $q^*(p)$."""

    @abstractmethod
    def _cost(self, points: torch.Tensor) -> torch.Tensor:
        r"""Return the running cost $\ell(x)$ at `points`."""

    @abstractmethod
    def _cell_cost(self, points: torch.Tensor, spacing: float) -> torch.Tensor:
        r"""Return the average of $\ell$ over the cells around `points`."""

    def _register_coefficient(
        self,
        name: str,
        value: torch.Tensor | float,
        *,
        device: torch.device | str | None,
        dtype: torch.dtype | None,
    ) -> None:
        """Register a coefficient as a parameter, a buffer or a new buffer.

        A tensor is registered as it is, as a parameter when it is an
        `nn.Parameter`. A Python number becomes a tensor of `dtype` on
        `device`, the default dtype of PyTorch when `dtype` is `None`.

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

    def _device(self) -> torch.device:
        """Return the device of the coefficients."""
        return coefficient_device(self)

    def _dtypes(self, *inputs: torch.Tensor | float) -> tuple[torch.dtype, torch.dtype]:
        """Return the working dtype and the result dtype of a computation."""
        return coefficient_dtypes(self, *inputs)

    def _node_inputs(
        self, *values: torch.Tensor | float, work: torch.dtype
    ) -> _Prepared:
        """Cast per-node inputs to `work` and give them a grid dimension."""
        return tuple(
            _per_node(value.to(work)) if isinstance(value, torch.Tensor) else value
            for value in values
        )
