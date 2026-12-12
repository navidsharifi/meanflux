"""Equilibrium solvers of the mean field games of MeanFlux.

A solver is run with `solver.solve(problem)`. `FixedPointSolver` solves a
`meanflux.core.FiniteHorizonProblem` by damped fixed-point iteration on the
density.
"""

from meanflux.solvers.fixed_point import FixedPointSolver

__all__ = ["FixedPointSolver"]
