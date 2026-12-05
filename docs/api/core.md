---
icon: lucide/box
---

# Core

`meanflux.core` holds the mathematical objects and the policies that every
model and solver shares. The classes are also available from the package
root, for example `from meanflux import Grid`.

## Grids

::: meanflux.core.grid
    options:
      members:
        - Grid
        - TimeGrid

## Supply network

`SupplyNetwork` is a `torch.nn.Module`. Its edges are an index tensor that
moves with `.to()`, together with any problem that holds the network.

<div class="mf-figure" data-figure="network" data-src="../../assets/figures/network.json"></div>
<p class="mf-caption">Goods move from every supplier to its customers and
orders move back. Each node is sized by the total demand of the leaves it
serves, computed level by level with <code>sum_customers</code>.</p>

::: meanflux.core.network
    options:
      members:
        - SupplyNetwork

## Hamiltonian

`Hamiltonian` is the abstract base of the Hamiltonians of
[`meanflux.hamiltonians`](hamiltonians.md). It turns the mathematics of a
subclass into the numerical Hamiltonian, the upwind drifts and the cell
averages of the running cost that the schemes use.

::: meanflux.core.hamiltonian_base
    options:
      members:
        - Hamiltonian

## Solvers

Every equilibrium solver derives from `Solver` and runs with
`solver.solve(problem)`. It tracks convergence with `ConvergenceStatus`,
one flag, iteration count and residual per scenario, held on the device.
A converged scenario is frozen, so a batched solve returns what each
scenario would give alone, and the host reads one value every
`check_interval` iterations. The first solver, and a figure of its
convergence per scenario, come with the finite-horizon problem.

::: meanflux.core.solver_base
    options:
      members:
        - Solver

::: meanflux.core.convergence
    options:
      members:
        - ConvergenceStatus

## Precision

::: meanflux.core.precision
    options:
      members:
        - working_dtype
