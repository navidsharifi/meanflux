"""Equilibrium solvers of the mean field games of MeanFlux.

A solver is run with `solver.solve(problem)`. `FixedPointSolver` solves a
`meanflux.core.FiniteHorizonProblem` of independent nodes by damped
fixed-point iteration on the density, and `NewtonSolver` solves the same
problem by Newton's method on the HJB equations of all time steps.
`ErgodicSolver` solves a `meanflux.core.ErgodicProblem` of independent nodes
by Newton's method on the whole discrete system. `GaussSeidelSolver` solves
either problem when its nodes form a supply network, by block Gauss-Seidel
sweeps over the levels, calling one of the node solvers on each.
`ContinuationSolver` solves the problems along a batch dimension with any
of them, each from the equilibrium of the one before.
"""

from meanflux.solvers.continuation import ContinuationSolver
from meanflux.solvers.ergodic import ErgodicSolver
from meanflux.solvers.fixed_point import FixedPointSolver
from meanflux.solvers.gauss_seidel import GaussSeidelSolver
from meanflux.solvers.newton import NewtonSolver

__all__ = [
    "ContinuationSolver",
    "ErgodicSolver",
    "FixedPointSolver",
    "GaussSeidelSolver",
    "NewtonSolver",
]
