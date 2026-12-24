"""MeanFlux public API.

MeanFlux solves mean field games of multi-echelon supply chains and reports
shortage risk as differentiable functionals of the equilibrium.

The main mathematical objects are re-exported here, so that
``from meanflux import Grid`` works. Functions stay in their subpackage, for
example ``meanflux.numerics.solve_tridiagonal``, in the way PyTorch keeps
``torch.linalg.solve``. No workflow function lives at the root. An algorithm
is run with ``solver.solve(problem)``.
"""

from meanflux import core, coupling, hamiltonians, numerics, solvers
from meanflux._version import __version__
from meanflux.core import (
    CouplingCost,
    ErgodicProblem,
    ErgodicResult,
    FiniteHorizonProblem,
    FiniteHorizonResult,
    Grid,
    Hamiltonian,
    Solver,
    SupplyNetwork,
    TimeGrid,
)
from meanflux.coupling import LocalCouplingCost, MeanTargetCouplingCost
from meanflux.hamiltonians import LinearQuadraticHamiltonian, OrderRateHamiltonian
from meanflux.solvers import (
    ContinuationSolver,
    ErgodicSolver,
    FixedPointSolver,
    GaussSeidelSolver,
    NewtonSolver,
)

__all__ = [
    "ContinuationSolver",
    "CouplingCost",
    "ErgodicProblem",
    "ErgodicResult",
    "ErgodicSolver",
    "FiniteHorizonProblem",
    "FiniteHorizonResult",
    "FixedPointSolver",
    "GaussSeidelSolver",
    "Grid",
    "Hamiltonian",
    "LinearQuadraticHamiltonian",
    "LocalCouplingCost",
    "MeanTargetCouplingCost",
    "NewtonSolver",
    "OrderRateHamiltonian",
    "Solver",
    "SupplyNetwork",
    "TimeGrid",
    "__version__",
    "core",
    "coupling",
    "hamiltonians",
    "numerics",
    "solvers",
]
