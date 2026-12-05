"""Base class of the equilibrium solvers.

A solver is the algorithm, and a problem is the mathematics it is applied
to. The problem never builds its solver, and the options of an algorithm,
such as `max_iter`, `tol` and `check_interval`, live on the solver (lesson
L3 of Optora). An algorithm is run with `solver.solve(problem)`, which is
`solver(problem)`, so the hooks of `torch.nn.Module`, `torch.compile` and
`torch.func.functional_call` see every solve.

`Solver` is a `torch.nn.Module`, unlike Optora's plain base class, because
the neural solvers planned for MeanFlux own networks. The finite-difference
solvers hold Python options only.
"""

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from torch import nn

__all__ = ["Solver"]

_ProblemT = TypeVar("_ProblemT")
_ResultT = TypeVar("_ResultT")


class Solver(nn.Module, ABC, Generic[_ProblemT, _ResultT]):
    """Algorithm that turns a problem into a result.

    `Solver` is generic in the problem and the result, so a subclass states
    what it solves, for example `Solver[FiniteHorizonProblem,
    FiniteHorizonResult]`, and code that needs any solver of a problem
    accepts all of them. A subclass implements `forward`, which writes no
    buffer, parameter or attribute, so that the module holds no state
    between solves.

    Example:
        >>> import torch
        >>> from meanflux import Solver
        >>> class Halving(Solver[torch.Tensor, torch.Tensor]):
        ...     def forward(self, problem: torch.Tensor) -> torch.Tensor:
        ...         return problem / 2
        >>> Halving().solve(torch.tensor(3.0))
        tensor(1.5000)
    """

    @abstractmethod
    def forward(self, problem: _ProblemT) -> _ResultT:
        """Solve `problem`.

        Args:
            problem: The problem to solve.

        Returns:
            Its result.
        """

    def solve(self, problem: _ProblemT) -> _ResultT:
        """Solve `problem`, the same as calling the solver.

        Args:
            problem: The problem to solve.

        Returns:
            The result of `forward`.
        """
        result: _ResultT = self(problem)
        return result
