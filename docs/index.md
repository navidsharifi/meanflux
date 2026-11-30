---
icon: lucide/house
---

# MeanFlux

MeanFlux is a PyTorch library for mean field games of supply chains. Each
tier of a multi-echelon network is modelled as a large population of firms
that manage their own inventory. At equilibrium the network solves a coupled
system of Hamilton-Jacobi-Bellman and Fokker-Planck equations[^1][^2], and
shortage risk is computed from the equilibrium inventory density.

!!! warning "Pre-alpha"

    No equilibrium solver has been released yet. This site documents the
    development version on GitHub and grows with the library. The API
    reference lists what is implemented today. Version 0.0.1 on PyPI is a
    placeholder without functionality.

## Planned scope

- Finite-horizon and stationary (ergodic) equilibria on tree networks.
- Monotone finite-difference solvers[^3] that run on the GPU and are batched
  over scenarios.
- Shortage-risk functionals of the equilibrium, namely the stockout
  probability, the expected backlog, the fill rate, the conditional
  value-at-risk of the shortfall[^4] and the time to stockout.
- Gradients of these functionals with respect to costs, volatilities and
  demand, obtained by implicit differentiation through the equilibrium.

## Where to go next

<div class="grid cards" markdown>

-   :lucide-download:{ .lg .middle } __Installation__

    ---

    Requirements, a GPU or CPU build of PyTorch, and an install from source.

    [:octicons-arrow-right-24: Install](installation.md)

-   :lucide-sigma:{ .lg .middle } __Mathematical formulations__

    ---

    The equations that the solvers discretise, with references.

    [:octicons-arrow-right-24: Read](formulations.md)

-   :lucide-book-open:{ .lg .middle } __API reference__

    ---

    Generated from the docstrings of the package.

    [:octicons-arrow-right-24: Browse](api/index.md)

</div>

[^1]: J.-M. Lasry and P.-L. Lions (2007). Mean field games. *Japanese Journal of Mathematics*, 2(1), 229-260.
[^2]: M. Huang, R. P. Malhamé and P. E. Caines (2006). Large population stochastic dynamic games. *Communications in Information and Systems*, 6(3), 221-252.
[^3]: Y. Achdou and I. Capuzzo-Dolcetta (2010). Mean field games: numerical methods. *SIAM Journal on Numerical Analysis*, 48(3), 1136-1162.
[^4]: R. T. Rockafellar and S. Uryasev (2000). Optimization of conditional value-at-risk. *Journal of Risk*, 2(3), 21-41.
