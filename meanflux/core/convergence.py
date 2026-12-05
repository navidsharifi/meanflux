r"""Convergence of iterative solvers, tracked per scenario on the device.

An equilibrium solver iterates until the residual of its discrete system
falls below a tolerance. Testing that with a Python `if` reads the residual
on the host at every iteration, and each read waits for the device to
finish all queued work (lesson L9 of Optora). `ConvergenceStatus` keeps the
whole state on the device instead.

- It holds one flag, one iteration count and one residual per scenario,
  with the batch shape of the solve.
- `ConvergenceStatus.update` is elementwise and returns a new record, so
  the loop carries a value and no object holds hidden state.
- `ConvergenceStatus.freeze` keeps the iterate of a converged scenario
  unchanged. A batched solve then returns, for every scenario, what a solve
  of that scenario alone returns, and the result does not depend on how
  often the host looks at the flags.
- `ConvergenceStatus.should_stop` reads one value on the host, whether
  every scenario has converged, once every `check_interval` iterations.

A host read costs a fixed time, while an iteration of an equilibrium solver
costs a whole sweep of the time grid. The right `check_interval` therefore
depends on the solver, which chooses and documents it (lesson L12).

Optora judges convergence jointly over the batch, so a fast element keeps
iterating while the slowest one converges. The flags here are per
scenario, and freezing them costs no host read.

Example:
    Newton's iteration for the square root of each entry, which converges
    at a different step for each scenario.

    >>> import torch
    >>> from meanflux.core import ConvergenceStatus
    >>> target = torch.tensor([4.0, 9.0, 2.0], dtype=torch.float64)
    >>> root = target.clone()
    >>> status = ConvergenceStatus.start((root * root - target).abs(), tol=1e-12)
    >>> for iteration in range(50):
    ...     step = 0.5 * (root + target / root)
    ...     root = status.freeze(root, step)
    ...     status = status.update((root * root - target).abs(), tol=1e-12)
    ...     if status.should_stop(iteration, check_interval=5):
    ...         break
    >>> root
    tensor([2.0000, 3.0000, 1.4142], dtype=torch.float64)
    >>> status.converged
    tensor([True, True, True])
"""

from dataclasses import dataclass
from typing import Self

import torch

from meanflux.core._transforms import vmap_active
from meanflux.core._validation import positive_float, validate_count

__all__ = ["ConvergenceStatus"]


@dataclass(frozen=True)
class ConvergenceStatus:
    """Convergence state of an iterative solve, one entry per scenario.

    The fields stay on the device of the solve. Reading one of them on the
    host, for example with `bool(status.converged.all())`, waits for the
    device, so a solver reads them only at its checkpoints.

    Attributes:
        converged: Whether the residual of each scenario has fallen below
            the tolerance, boolean, with the batch shape of the solve.
        num_iterations: Number of iterations each scenario took to
            converge, or the number it ran without converging, int64.
        residual: Residual of each scenario at its last active iteration.
            It is detached from autograd.
    """

    converged: torch.Tensor
    num_iterations: torch.Tensor
    residual: torch.Tensor

    @classmethod
    def start(cls, residual: torch.Tensor, *, tol: float) -> Self:
        """Record the residual of the starting iterate, before any iteration.

        A scenario that starts at its solution is converged after zero
        iterations.

        Args:
            residual: Nonnegative residual of each scenario, with the batch
                shape of the solve (a scalar for a single problem).
            tol: Positive tolerance. A residual converges when it is below
                `tol`, so `nan` never converges.

        Returns:
            The status before the first iteration.

        Raises:
            TypeError: If `residual` is not a real floating-point tensor or
                `tol` is not a Python real number.
            ValueError: If `tol` is not finite and positive.
        """
        tol = positive_float(tol, "tol")
        if not residual.dtype.is_floating_point:
            raise TypeError(
                f"Expected a floating-point residual, got {residual.dtype}."
            )
        residual = residual.detach()
        return cls(
            converged=residual < tol,
            num_iterations=torch.zeros(
                residual.shape, dtype=torch.int64, device=residual.device
            ),
            residual=residual,
        )

    def update(self, residual: torch.Tensor, *, tol: float) -> Self:
        """Record the residual after one iteration, without a host read.

        The count and the residual of a converged scenario stay as they
        were, so they report the iteration at which the scenario converged,
        as a loop that stopped right then would.

        Args:
            residual: Residual of each scenario after the iteration.
            tol: Positive tolerance, the one given to `start`.

        Returns:
            The status after the iteration.

        Raises:
            ValueError: If `tol` is not finite and positive.
        """
        tol = positive_float(tol, "tol")
        residual = torch.where(self.converged, self.residual, residual.detach())
        return type(self)(
            converged=self.converged | (residual < tol),
            num_iterations=self.num_iterations + ~self.converged,
            residual=residual,
        )

    def freeze(self, previous: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
        """Keep the iterate of every converged scenario unchanged.

        The flags broadcast over the trailing dimensions of the iterate, so
        an iterate of shape `(*batch, V, Nt + 1, Nx)` is frozen per scenario.

        Args:
            previous: Iterate before the update, shape `(*batch, ...)`.
            current: Iterate after the update, of the same shape.

        Returns:
            `previous` for converged scenarios and `current` for the others.

        Raises:
            ValueError: If `current` has fewer dimensions than the flags.
        """
        extra = current.dim() - self.converged.dim()
        if extra < 0:
            raise ValueError(
                f"Expected an iterate with at least {self.converged.dim()} "
                f"dimensions, got {current.dim()}."
            )
        mask = self.converged.reshape(self.converged.shape + (1,) * extra)
        return torch.where(mask, previous, current)

    def should_stop(self, iteration: int, *, check_interval: int) -> bool:
        """Tell whether every scenario has converged, reading the host rarely.

        Only every `check_interval`-th iteration is a checkpoint, and only a
        checkpoint reads the flags, one host synchronisation. Inside
        `torch.func.vmap` the flags have one value per mapped element and
        none to read, so the loop runs its whole budget, which freezing
        makes exact.

        Args:
            iteration: Zero-based index of the iteration just done.
            check_interval: Number of iterations between two checkpoints.

        Returns:
            Whether this is a checkpoint and every scenario has converged.

        Raises:
            TypeError: If `check_interval` is not a Python integer.
            ValueError: If `check_interval < 1`.
            RuntimeError: If reading the flags fails for a reason other than
                `vmap`.
        """
        validate_count(check_interval, "check_interval", minimum=1)
        if (iteration + 1) % check_interval != 0:
            return False
        try:
            return bool(self.converged.all())
        except RuntimeError:
            if not vmap_active():
                raise
            return False
