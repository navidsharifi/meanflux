"""Module that runs a solve on the problem it holds.

`torch.func.functional_call` swaps the tensors of a module for the duration
of its `forward` and restores them after. A problem has no `forward`, so
the solvers wrap it in `_ProblemAdapter` to solve it with other tensors:
`FixedPointSolver` with the scenarios of one chunk, and `GaussSeidelSolver`
with the nodes of one level of a network.
"""

from collections.abc import Callable
from typing import Generic, TypeVar

from torch import nn

_ProblemT = TypeVar("_ProblemT", bound=nn.Module)
_ResultT = TypeVar("_ResultT")


class _ProblemAdapter(nn.Module, Generic[_ProblemT]):
    """Module that applies a function to the problem it holds."""

    def __init__(self, problem: _ProblemT) -> None:
        """Hold `problem` as a submodule."""
        super().__init__()
        self.problem = problem

    def forward(self, function: Callable[[_ProblemT], _ResultT]) -> _ResultT:
        """Return `function(problem)`."""
        return function(self.problem)
