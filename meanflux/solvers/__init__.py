"""Equilibrium solvers of the mean field games of MeanFlux.

A solver is run with `solver.solve(problem)`. `FixedPointSolver` solves a
`meanflux.core.FiniteHorizonProblem` of independent nodes by damped
fixed-point iteration on the density, `GaussSeidelSolver` solves one whose
nodes form a supply network by block Gauss-Seidel sweeps over the levels,
calling a node solver on each, and `ErgodicSolver` solves a
`meanflux.core.ErgodicProblem` by Newton's method on the whole discrete
system.
"""

from meanflux.solvers.ergodic import ErgodicSolver
from meanflux.solvers.fixed_point import FixedPointSolver
from meanflux.solvers.gauss_seidel import GaussSeidelSolver

__all__ = ["ErgodicSolver", "FixedPointSolver", "GaussSeidelSolver"]
