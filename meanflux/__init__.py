"""MeanFlux public API.

MeanFlux solves mean field games of multi-echelon supply chains and reports
shortage risk as differentiable functionals of the equilibrium.

The main mathematical objects are re-exported here, so that
``from meanflux import Grid`` works. Functions stay in their subpackage, for
example ``meanflux.numerics.solve_tridiagonal``, in the way PyTorch keeps
``torch.linalg.solve``. No workflow function lives at the root. An algorithm
is run with ``solver.solve(problem)``.
"""

from meanflux import core, hamiltonians, numerics
from meanflux._version import __version__
from meanflux.core import (
    FiniteHorizonProblem,
    FiniteHorizonResult,
    Grid,
    Hamiltonian,
    Solver,
    SupplyNetwork,
    TimeGrid,
)
from meanflux.hamiltonians import LinearQuadraticHamiltonian, OrderRateHamiltonian

__all__ = [
    "FiniteHorizonProblem",
    "FiniteHorizonResult",
    "Grid",
    "Hamiltonian",
    "LinearQuadraticHamiltonian",
    "OrderRateHamiltonian",
    "Solver",
    "SupplyNetwork",
    "TimeGrid",
    "__version__",
    "core",
    "hamiltonians",
    "numerics",
]
