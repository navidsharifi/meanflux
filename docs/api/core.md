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
`sum_customers` carries a quantity from the customers of every node to it,
and `gather_supplier`, its adjoint, carries a quantity from every supplier
to its customers. Neither uses a scatter-add, so both, and their
gradients, give the same bits on every run and every device.

<div class="mf-figure" data-figure="network" data-src="../../assets/figures/network.json"></div>
<p class="mf-caption">Goods move from every supplier to its customers and
orders move back. Each node is sized by the total demand of the leaves it
serves, computed level by level with <code>sum_customers</code>.</p>

A problem with a network couples its nodes. Both problems take the network
through three arguments, and
[`GaussSeidelSolver`](solvers.md#gauss-seidel-sweeps) solves the coupled
game.

| Argument | Meaning | Default |
| --- | --- | --- |
| `network` | the `SupplyNetwork` of the $V$ nodes | `None`, independent nodes |
| `population_weight` | mass of the firms at each node per unit mass of firms at its supplier, shape `(*batch, V)` or a scalar | 1 |
| `rationing` | whether the stockouts of a supplier lower the fill factor of its customers | `True` |

The demand and the fill factor given to a problem keep their meaning in a
network. The demand of a node is added to the orders of its customers, so
at a leaf it is the demand of the end customers, and the fill factor
multiplies the share that the supplier fills.

::: meanflux.core.network
    options:
      members:
        - SupplyNetwork

## Hamiltonian

`Hamiltonian` is the abstract base of the Hamiltonians of
[`meanflux.hamiltonians`](hamiltonians.md). It turns the mathematics of a
subclass into the numerical Hamiltonian, the upwind drifts and the cell
averages of the running cost that the schemes use. A Newton iteration of
`hjb_step` needs the numerical Hamiltonian and its drifts at the same
differences, and `numerical_hamiltonian_and_drifts` returns all three from
one preparation of the coefficients, with more than a quarter fewer tensor
operations than the two separate calls.

::: meanflux.core.hamiltonian_base
    options:
      members:
        - Hamiltonian

## Coupling cost

`CouplingCost` is the abstract base of the coupling costs of
[`meanflux.coupling`](coupling.md). A subclass gives the formula of
$f(x, m)$ on the cells of the grid, and the base class checks the density
and handles the dtypes, as `Hamiltonian` does for the running cost.

::: meanflux.core.coupling_cost_base
    options:
      members:
        - CouplingCost

## Finite-horizon problem

`FiniteHorizonProblem` holds the data of the mean field game of $V$ nodes:
the Hamiltonian, the grids, the demand, the fill factor, the volatility,
the initial density, the terminal cost, an optional coupling cost and an
optional supply network. It is a `torch.nn.Module`, so `problem.to(device)`
moves all of it and `problem.parameters()` lists the coefficients passed as
`nn.Parameter`. A solver returns a `FiniteHorizonResult`, the value
function, the density and the order rate at every time point.

| Tensor | Shape |
| --- | --- |
| Coefficient per node (volatility, costs) | `(*batch, V)` or a scalar |
| Path in time (demand, fill factor) | `(*batch, V, 1)`, `(*batch, V, Nt + 1)` or a scalar |
| Function on the grid (initial density, terminal cost) | `(*batch, V, Nx)` or `(Nx,)` |
| Trajectory of the result, and the optional `density_guess` | `(*batch, V, Nt + 1, Nx)` |
| `relative_boundary_density()` of the result | `(*batch, V, Nt + 1, 2)` |

Both ends of the grid reflect, so a density that reaches an end during the
horizon keeps its mass there instead of losing it, and the solve still
converges with mass one. `relative_boundary_density()` gives the density at
both ends divided by its largest value at every time point, which is 1 when
the mass piles up at an end and very small while the density decays inside
the grid. `FixedPointSolver(validate=True)` and `NewtonSolver(validate=True)`
warn when it exceeds $10^{-3}$ at any time point. The
[ergodic problem](#ergodic-problem) reports its stationary density in the
same way.

<div class="mf-figure" data-figure="boundary-density" data-src="../../assets/figures/boundary_density.json"></div>
<p class="mf-caption">Two games, each solved by <code>NewtonSolver</code> on a
grid that truncates the density and on a longer grid with the same spacing,
computed with MeanFlux at build time. In the first game the firms order less
than the demand, so the density moves to the lower end, and the ratio on the
short grid passes the bound during the horizon. In the second game the
target of the firms lies next to the upper end, and the ratio is above the
bound from the start. On the longer grids it stays below. Every solve
converges with mass one, so the residual does not show the truncation.
Choose a game, play the animation, and hover to move the time.</p>

A solver starts from the `density_guess` of the problem when it has one,
as [Starting from a guess](solvers.md#starting-from-a-guess) describes.

::: meanflux.core.finite_horizon
    options:
      members:
        - FiniteHorizonProblem
        - FiniteHorizonResult

## Ergodic problem

`ErgodicProblem` holds the same data of the $V$ nodes without a horizon, an
initial density or a terminal cost, and describes the stationary regime of
the firms. Nothing depends on time there, so the demand and the fill factor
are coefficients per node. A solver returns an `ErgodicResult`, the relative value
function, the stationary density, the order rate and the ergodic constant,
the long-run average cost of a firm. Both problems share their checks and
their batch rules.

| Tensor | Shape |
| --- | --- |
| Coefficient per node (demand, fill factor, volatility, costs) | `(*batch, V)` or a scalar |
| Value, stationary density and order rate of the result | `(*batch, V, Nx)` |
| Optional `density_guess` | `(*batch, V, Nx)` or `(Nx,)` |
| Ergodic constant of the result | `(*batch, V)` |
| `relative_boundary_density()` of the result | `(*batch, V, 2)` |

[`ErgodicSolver`](solvers.md#ergodic-solver) solves the problem, and its
figure compares the result with long finite-horizon solves.

Both ends of the grid reflect, so a grid that is too short for a node keeps
its stationary density at an end instead of losing mass. This happens when
ordering at the demand costs more than the largest backlog on the grid,
and the stockout probability of the node is then 1.
`relative_boundary_density()` gives the density at both ends divided by its
largest value, which is 1 in that case and very small for a density that
decays inside the grid. `ErgodicSolver(validate=True)` warns when it exceeds
$10^{-3}$.

::: meanflux.core.ergodic
    options:
      members:
        - ErgodicProblem
        - ErgodicResult

## Solvers

Every equilibrium solver derives from `Solver` and runs with
`solver.solve(problem)`. It tracks convergence with `ConvergenceStatus`,
one flag, iteration count and residual per scenario, held on the device.
A converged scenario is frozen, so a batched solve returns what each
scenario would give alone, and the host reads one value every
`check_interval` iterations. The solvers themselves, with a figure of
their convergence per scenario, are in [`meanflux.solvers`](solvers.md).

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
