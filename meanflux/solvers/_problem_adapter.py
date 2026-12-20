"""Module that runs a solve on the problem it holds.

`torch.func.functional_call` swaps the tensors of a module for the duration
of its `forward` and restores them after. A problem has no `forward`, so
the solvers wrap it in `_ProblemAdapter` to solve it with other tensors:
`FixedPointSolver` with the scenarios of one chunk, and `GaussSeidelSolver`
with the nodes of one level of a network.
"""

from collections.abc import Callable

from torch import nn

from meanflux.core.finite_horizon import FiniteHorizonProblem, FiniteHorizonResult


class _ProblemAdapter(nn.Module):
    """Module that applies a function to the problem it holds."""

    def __init__(self, problem: FiniteHorizonProblem) -> None:
        """Hold `problem` as a submodule."""
        super().__init__()
        self.problem = problem

    def forward(
        self, function: Callable[[FiniteHorizonProblem], FiniteHorizonResult]
    ) -> FiniteHorizonResult:
        """Return `function(problem)`."""
        return function(self.problem)
