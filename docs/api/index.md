---
icon: lucide/book-open
---

# API reference

This reference is generated from the docstrings of the package. A name is
part of the public interface when it is listed in the `__all__` of
`meanflux` or of one of its subpackages.

| Subpackage | Contents |
| --- | --- |
| [`meanflux.core`](core.md) | State and time grids, supply network, base classes of the Hamiltonians, the coupling costs and the solvers, the finite-horizon and ergodic problems and their results, convergence per scenario, working precision |
| [`meanflux.coupling`](coupling.md) | Coupling costs through which the density enters the running cost of a firm, and the order flow and the fill factor between the nodes of a supply network |
| [`meanflux.hamiltonians`](hamiltonians.md) | Hamiltonians with a quadratic cost of ordering |
| [`meanflux.numerics`](numerics.md) | Upwind operators, implicit HJB and Fokker-Planck time steps, quadrature, batched tridiagonal solver |
| [`meanflux.solvers`](solvers.md) | Equilibrium solvers of the finite-horizon and the ergodic game, Gauss-Seidel sweeps over a supply network, and continuation along a sequence of games, run with `solver.solve(problem)` |

::: meanflux
    options:
      members:
        - __version__
