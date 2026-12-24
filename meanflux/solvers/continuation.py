r"""Natural-parameter continuation along a batch dimension of a problem.

A game whose coupling is not monotone can have several equilibria (Bardi
and Fischer, 2019), and a solver returns the one that its start leads to.
Continuation follows an equilibrium while a parameter of the game changes.
The problems of a sequence, indexed by $k = 0, \dots, K - 1$, differ in a
parameter $\theta_k$, and each is solved from the equilibrium of the one
before,

$$
m_k = S(\theta_k;\, m_{k - 1}), \qquad k = 1, \dots, K - 1,
$$

where $S(\theta; m)$ denotes the density that the solver returns for the
parameter $\theta$ from the guess $m$. This is natural-parameter
continuation with the solution of the last point as predictor (Allgower
and Georg, 1990). While the equilibrium that is followed
changes continuously with the parameter, the guess stays next to it, and
the solve converges to the same branch in few iterations. At a fold the
branch ends, and the solve converges to another one.

`ContinuationSolver` takes the sequence as one batch dimension of a
problem, so that every tensor of the problem may change along it, for
example a cost of the Hamiltonian, the strength of a coupling cost or the
demand. Point $k$ is the problem of index $k$ of that dimension, solved by
the wrapped solver under `torch.func.functional_call` with the density of
point $k - 1$ as its `density_guess`. The first point starts from the
guess of the problem, and from the start of the wrapped solver without
one. The other batch dimensions are scenarios as before, each followed on
its own. With `reverse=True` the points are visited from the last to the
first.

Two passes in opposite directions detect several equilibria. Where they
return different densities for one point, the game has at least two
equilibria there. Where they agree, the passes give no evidence of a
second one, which a branch that neither pass reaches would still leave
undetected.

The loop over the points is sequential and its length is the size of the
batch dimension, so it reads no tensor value. The solver adds no host
synchronisation to those of the wrapped solver. At its peak it holds the
outputs of every point, the density of one point as the next guess, and
the peak of one solve of the wrapped solver on the scenarios of one point.

References:
    E. L. Allgower and K. Georg (1990). *Numerical Continuation Methods: An
    Introduction*. Springer Series in Computational Mathematics 13.

    M. Bardi and M. Fischer (2019). On non-uniqueness and uniqueness of
    solutions in finite-horizon mean field games. *ESAIM: Control,
    Optimisation and Calculus of Variations*, 25, 44.
"""

import dataclasses
from typing import TypeVar

import torch

from meanflux.core.convergence import ConvergenceStatus
from meanflux.core.ergodic import ErgodicProblem, ErgodicResult
from meanflux.core.finite_horizon import FiniteHorizonProblem, FiniteHorizonResult
from meanflux.core.solver_base import Solver
from meanflux.solvers._problem_adapter import _ProblemAdapter

__all__ = ["ContinuationSolver"]

_ProblemT = TypeVar("_ProblemT", FiniteHorizonProblem, ErgodicProblem)
_ResultT = TypeVar("_ResultT", FiniteHorizonResult, ErgodicResult)


def _store(
    outputs: dict[str, torch.Tensor],
    point: FiniteHorizonResult | ErgodicResult,
    index: int,
    points: int,
) -> None:
    """Write the tensor fields of the result of one point into `outputs`.

    The outputs are allocated from the first point that is stored, so that
    under `torch.func.vmap` they are batched as the points are.
    """
    for field in dataclasses.fields(point):
        if field.name == "status":
            continue
        tensor: torch.Tensor = getattr(point, field.name)
        if field.name not in outputs:
            outputs[field.name] = tensor.new_empty(points, *tensor.shape)
        outputs[field.name][index] = tensor


class ContinuationSolver(Solver[_ProblemT, _ResultT]):
    r"""Solve the problems along a batch dimension, each from the one before.

    The algorithm of the module description. The solver holds the wrapped
    solver and Python options only, and it solves the problems that the
    wrapped solver solves.

    Args:
        solver: Solver of the problem of one point, any solver of a
            `meanflux.core.FiniteHorizonProblem` or of a
            `meanflux.core.ErgodicProblem`. Its options, its tolerance among
            them, apply to every point.
        dim: Batch dimension of the problem that indexes the points. A
            negative value counts from the last batch dimension, as in
            PyTorch. Defaults to 0.
        reverse: Whether the points are visited from the last to the first.
            Defaults to `False`.

    Raises:
        TypeError: If `solver` is not a `meanflux.core.Solver`, `dim` is not
            a Python integer, or `reverse` is not a `bool`.

    Example:
        The stationary game with a congestion cost $\beta m(x)$, followed
        from $\beta = 0$ to $\beta = 4$. The coupling is monotone, so both
        passes return the same equilibria.

        >>> import torch
        >>> from meanflux import (
        ...     ContinuationSolver, ErgodicProblem, ErgodicSolver, Grid,
        ...     LocalCouplingCost, OrderRateHamiltonian,
        ... )
        >>> strengths = torch.linspace(0.0, 4.0, 5, dtype=torch.float64)
        >>> problem = ErgodicProblem(
        ...     hamiltonian=OrderRateHamiltonian(1.0, 0.1, 1.0, dtype=torch.float64),
        ...     grid=Grid(lower=-4.0, upper=8.0, size=61),
        ...     demand=1.0,
        ...     volatility=0.5,
        ...     coupling_cost=LocalCouplingCost(strengths[:, None]),
        ... )
        >>> solver = ErgodicSolver(tol=1e-10)
        >>> forward = ContinuationSolver(solver).solve(problem)
        >>> backward = ContinuationSolver(solver, reverse=True).solve(problem)
        >>> forward.density.shape
        torch.Size([5, 1, 61])
        >>> bool(forward.status.converged.all())
        True
        >>> torch.allclose(forward.density, backward.density, atol=1e-8)
        True
    """

    solver: Solver[_ProblemT, _ResultT]

    def __init__(
        self,
        solver: Solver[_ProblemT, _ResultT],
        *,
        dim: int = 0,
        reverse: bool = False,
    ) -> None:
        """Check and store the wrapped solver and the options."""
        super().__init__()
        if not isinstance(solver, Solver):
            raise TypeError(
                f"Expected solver to be a Solver, got {type(solver).__name__}."
            )
        if isinstance(dim, bool) or not isinstance(dim, int):
            raise TypeError(
                f"Expected dim to be a Python integer, got {type(dim).__name__}."
            )
        if not isinstance(reverse, bool):
            raise TypeError(
                f"Expected reverse to be a bool, got {type(reverse).__name__}."
            )
        self.solver = solver
        self.dim = dim
        self.reverse = reverse

    def extra_repr(self) -> str:
        """Show the options."""
        return f"dim={self.dim}, reverse={self.reverse}"

    def forward(self, problem: _ProblemT) -> _ResultT:
        """Solve every point of `problem` along `dim`, in order.

        Args:
            problem: The game to solve, whose batch dimension `dim` indexes
                the points. Its `density_guess`, when it has one, starts
                the first point only.

        Returns:
            The result of the wrapped solver with the batch shape of
            `problem`, in which index $k$ of the batch dimension `dim`
            holds point $k$, with a convergence status per point and
            scenario.

        Raises:
            TypeError: If `problem` is neither a `FiniteHorizonProblem` nor
                an `ErgodicProblem`.
            IndexError: If `dim` is not a batch dimension of `problem`.
            ValueError: If the batch dimension `dim` is empty.
        """
        if not isinstance(problem, (FiniteHorizonProblem, ErgodicProblem)):
            raise TypeError(
                "Expected problem to be a FiniteHorizonProblem or an "
                f"ErgodicProblem, got {type(problem).__name__}."
            )
        batch = len(problem.batch_shape)
        if not -batch <= self.dim < batch:
            raise IndexError(
                "Expected dim to be a batch dimension of the problem, whose batch "
                f"shape is {tuple(problem.batch_shape)}, got {self.dim}."
            )
        dim = self.dim % batch
        points = problem.batch_shape[dim]
        if points == 0:
            raise ValueError(f"The batch dimension {self.dim} of the problem is empty.")
        tensors = problem._tensors_along(dim)
        adapter = _ProblemAdapter(problem)
        order = range(points - 1, -1, -1) if self.reverse else range(points)
        outputs: dict[str, torch.Tensor] = {}
        statuses: list[ConvergenceStatus] = []
        guess: torch.Tensor | None = None
        for index in order:
            swapped = {
                f"problem.{name}": tensor[index] for name, tensor in tensors.items()
            }
            if guess is not None:
                swapped["problem.density_guess"] = guess
            point: _ResultT = torch.func.functional_call(
                adapter, swapped, (self.solver,)
            )
            _store(outputs, point, index, points)
            # The density itself and not its copy in the outputs, which later
            # points write to.
            guess, result_type = point.density, type(point)
            statuses.append(point.status)
            # The next solve then holds the density of this point only.
            del point
        if self.reverse:
            statuses.reverse()
        status = ConvergenceStatus(
            **{
                name: torch.stack([getattr(entry, name) for entry in statuses]).movedim(
                    0, dim
                )
                for name in ("converged", "num_iterations", "residual")
            }
        )
        return result_type(
            status=status,
            **{name: output.movedim(0, dim) for name, output in outputs.items()},
        )
