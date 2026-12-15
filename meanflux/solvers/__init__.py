"""Equilibrium solvers of the mean field games of MeanFlux.

A solver is run with `solver.solve(problem)`. `FixedPointSolver` solves a
`meanflux.core.FiniteHorizonProblem` by damped fixed-point iteration on the
density, and `ErgodicSolver` solves a `meanflux.core.ErgodicProblem` by
Newton's method on the whole discrete system.
"""

from meanflux.solvers.ergodic import ErgodicSolver
from meanflux.solvers.fixed_point import FixedPointSolver

__all__ = ["ErgodicSolver", "FixedPointSolver"]
