"""Tests for `meanflux.core.solver_base`.

A small Newton solver for square roots stands in for the equilibrium
solvers, so that the base class and `ConvergenceStatus` are tested
together, as a solver uses them.
"""

from dataclasses import dataclass

import pytest
import torch
from torch import nn

from meanflux import Solver
from meanflux.core import ConvergenceStatus


@dataclass(frozen=True)
class RootResult:
    root: torch.Tensor
    status: ConvergenceStatus


class SquareRootSolver(Solver[torch.Tensor, RootResult]):
    """Newton's iteration for the square root of every entry of a tensor."""

    def __init__(self, *, max_iter: int = 60, tol: float = 1e-12) -> None:
        super().__init__()
        self.max_iter = max_iter
        self.tol = tol

    def forward(self, problem: torch.Tensor) -> RootResult:
        root = problem.clone()
        status = ConvergenceStatus.start((root * root - problem).abs(), tol=self.tol)
        for iteration in range(self.max_iter):
            root = status.freeze(root, 0.5 * (root + problem / root))
            status = status.update((root * root - problem).abs(), tol=self.tol)
            if status.should_stop(iteration, check_interval=5):
                break
        return RootResult(root, status)


class ScaledSolver(Solver[torch.Tensor, torch.Tensor]):
    """A solver that owns a parameter, as a neural solver does."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(2.0))

    def forward(self, problem: torch.Tensor) -> torch.Tensor:
        return self.scale * problem


def test_solver_is_an_abstract_module() -> None:
    assert issubclass(Solver, nn.Module)
    with pytest.raises(TypeError, match="abstract"):
        Solver()  # type: ignore[abstract]


def test_solve_is_the_same_as_calling_the_solver() -> None:
    solver = SquareRootSolver()
    problem = torch.tensor([4.0, 2.0, 9.0], dtype=torch.float64)

    solved = solver.solve(problem)
    called = solver(problem)

    assert torch.equal(solved.root, called.root)
    # The solver stops once |root^2 - problem| < tol, its own tolerance.
    assert bool(((solved.root**2 - problem).abs() < solver.tol).all())
    assert bool(solved.status.converged.all())


def test_solve_runs_the_forward_hooks_of_the_module() -> None:
    solver = SquareRootSolver()
    calls: list[str] = []
    solver.register_forward_pre_hook(lambda module, inputs: calls.append("pre"))
    solver.register_forward_hook(lambda module, inputs, output: calls.append("post"))

    solver.solve(torch.tensor([4.0]))

    assert calls == ["pre", "post"]


def test_a_solver_with_options_only_holds_no_tensor() -> None:
    solver = SquareRootSolver(max_iter=10)

    assert list(solver.parameters()) == []
    assert list(solver.buffers()) == []
    assert solver.state_dict() == {}


def test_a_solver_that_owns_a_parameter_moves_and_trains_with_it() -> None:
    solver = ScaledSolver().to(torch.float64)

    solver.solve(torch.tensor([1.0, 2.0], dtype=torch.float64)).sum().backward()

    assert solver.scale.dtype == torch.float64
    assert solver.scale.grad is not None
    assert float(solver.scale.grad) == pytest.approx(3.0)


def test_solving_leaves_the_solver_unchanged() -> None:
    solver = SquareRootSolver(max_iter=7, tol=1e-9)
    before = dict(vars(solver))

    solver.solve(torch.tensor([4.0, 8.0], dtype=torch.float64))

    assert vars(solver) == before
