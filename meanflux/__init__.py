"""MeanFlux public API.

MeanFlux solves mean field games of multi-echelon supply chains and reports
shortage risk as differentiable functionals of the equilibrium.

The main mathematical objects are re-exported here, so that
``from meanflux import Grid`` works. Functions stay in their subpackage, for
example ``meanflux.numerics.solve_tridiagonal``, in the way PyTorch keeps
``torch.linalg.solve``. No workflow function lives at the root. An algorithm
is run with ``solver.solve(problem)``.
"""

from meanflux import core, numerics
from meanflux._version import __version__
from meanflux.core import Grid, SupplyNetwork, TimeGrid

__all__ = ["Grid", "SupplyNetwork", "TimeGrid", "__version__", "core", "numerics"]
