---
icon: lucide/house
---

<div class="hero" markdown>

![MeanFlux](assets/images/meanflux-mark.svg){ .hero__logo }

# MeanFlux { .hero__title }

<p class="hero__tagline" markdown>
A PyTorch library for <b>mean field games of supply chains</b>. It solves
for the equilibrium inventory of every tier of a supply network on the
GPU, and reports shortage risk as a differentiable function of the model.
</p>

<div class="hero__actions" markdown>

[Get started :octicons-arrow-right-24:](#install){ .md-button .md-button--primary }
[:fontawesome-brands-github: Star on GitHub](https://github.com/navidsharifi/meanflux){ .md-button }

</div>

</div>

<div class="badges" markdown>
[![PyPI](https://img.shields.io/pypi/v/meanflux?style=flat-square&color=00897b)](https://pypi.org/project/meanflux/)
[![Python](https://img.shields.io/badge/python-3.11%20to%203.14-00897b?style=flat-square)](https://github.com/navidsharifi/meanflux/blob/main/pyproject.toml)
[![License](https://img.shields.io/github/license/navidsharifi/meanflux?style=flat-square)](https://github.com/navidsharifi/meanflux/blob/main/LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/navidsharifi/meanflux/ci.yml?branch=main&style=flat-square&label=ci)](https://github.com/navidsharifi/meanflux/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/github/actions/workflow/status/navidsharifi/meanflux/docs.yml?branch=main&style=flat-square&label=docs)](https://github.com/navidsharifi/meanflux/actions/workflows/docs.yml)
</div>

!!! warning "Pre-alpha"

    The numerical core is being built, and no equilibrium solver is
    released yet. This site describes the development version on GitHub.
    Version 0.0.1 on PyPI only reserves the name.

## Overview

Each tier of a multi-echelon supply chain holds a large population of
firms that manage their own inventory. In a mean field game every firm
optimises against the distribution of all the others, and the equilibrium
is a pair of a value function $u$ and an inventory density $m$ that solves
a Hamilton-Jacobi-Bellman equation backward in time and a Fokker-Planck
equation forward in time[^1][^2],

$$
\begin{aligned}
-\partial_t u - \nu \, \partial_{xx} u + H(x, \partial_x u) &= f(x, m), \\
\partial_t m - \nu \, \partial_{xx} m - \partial_x \big( m \, \partial_p H(x, \partial_x u) \big) &= 0 .
\end{aligned}
$$

MeanFlux discretises this system with monotone finite differences[^3],
which keep mass and positivity exactly, and solves it for every node of a
supply network and every scenario of a batch at once. Shortage risk, such
as the probability of a stockout, is then an integral of $m$. The
derivations are in [Mathematical formulations](formulations.md).

## In action

<div class="mf-figure" data-figure="network" data-src="assets/figures/network.json"></div>
<p class="mf-caption">Goods move from every supplier to its customers and
orders move back. The demand sits at the leaves, and each node is sized by
the total demand it serves, computed level by level with
<code>SupplyNetwork.sum_customers</code>. Hover a node for its data.</p>

<div class="mf-figure" data-figure="tridiagonal" data-src="assets/figures/tridiagonal.json"></div>
<p class="mf-caption">Every implicit time step solves one tridiagonal
system per node and scenario. After k levels of parallel cyclic reduction
the system splits into 2<sup>k</sup> interleaved systems, which the Thomas
algorithm sweeps in parallel (highlighted rows). The chart counts the work
of one solve of 192 systems on 401 points. Each level halves the
sequential steps and adds arithmetic, and <code>solve_tridiagonal</code>
picks the number of levels from the batch and the device.</p>

Every figure on this site is drawn in the browser from data that
`python -m tools.figures` computes with MeanFlux when the site is built.

## Core components

<div class="grid cards" markdown>

-   :lucide-network:{ .lg .middle } __Supply network__

    ---

    `SupplyNetwork` stores a tree of suppliers and customers as index
    tensors, built from a supplier list, from edges, or as a serial or
    distribution network. `sum_customers` adds a quantity of the customers
    of every node and `gather_supplier` reads a quantity of its supplier,
    both with the same bits on every run.

    [:octicons-arrow-right-24: `meanflux.core`](api/core.md#supply-network)

-   :lucide-ruler:{ .lg .middle } __Grids__

    ---

    `Grid` and `TimeGrid` describe the uniform state and time grids of the
    schemes. They hold Python numbers only and build their points on any
    device.

    [:octicons-arrow-right-24: `meanflux.core`](api/core.md#grids)

-   :lucide-trending-up:{ .lg .middle } __Hamiltonians__

    ---

    `OrderRateHamiltonian` prices nonnegative orders against holding and
    backlog costs, and `LinearQuadraticHamiltonian` is the exact test case.
    Both give the monotone numerical Hamiltonian and its upwind drifts.

    [:octicons-arrow-right-24: `meanflux.hamiltonians`](api/hamiltonians.md)

-   :lucide-users:{ .lg .middle } __Coupling costs__

    ---

    `MeanTargetCouplingCost` makes each firm track a multiple of the mean
    inventory of its peers. With `LinearQuadraticHamiltonian` the
    equilibrium has a Gaussian closed form, the exact test of the solvers.
    Between the nodes of a network, `order_flow` carries the orders of the
    customers upstream and `fill_factor` the stockouts of a supplier
    downstream.

    [:octicons-arrow-right-24: `meanflux.coupling`](api/coupling.md)

-   :lucide-repeat:{ .lg .middle } __Equilibrium solvers__

    ---

    `FixedPointSolver` computes the equilibrium of a finite-horizon game by
    a damped fixed-point iteration on the density, with a fixed relaxation
    or one chosen per scenario by Aitken's rule. A solve with a fixed
    number of iterations reads nothing back from the GPU and can be
    captured whole in a CUDA graph, and with `cuda_graph=True` a solve
    that stops on its tolerance replays the iterations between two host
    reads from one graph. `NewtonSolver` solves the same system by
    Newton's method on the HJB equations of all time steps, with GMRES
    steps and a line search, and converges where the fixed point needs a
    tuned relaxation. `ErgodicSolver` solves the stationary
    game by Newton's method on the value, the stationary density and the
    ergodic constant, with the `cuda_graph` option of the fixed point. All
    three stop on the residual of the discrete system and freeze each
    scenario once it converges. `GaussSeidelSolver` couples the nodes of a
    supply network by sweeps over its levels, from the leaves to the root,
    around any of the three. `ContinuationSolver` follows an equilibrium
    along a sequence of games, each solved from the density of the one
    before, and two passes in opposite directions detect several
    equilibria.

    [:octicons-arrow-right-24: `meanflux.solvers`](api/solvers.md)

-   :lucide-arrow-left-right:{ .lg .middle } __Upwind operators__

    ---

    `one_sided_differences` and `upwind_generator` build the monotone
    scheme. The generator has nonnegative rates and rows that sum to zero,
    so its transpose moves a density without losing mass or sign.

    [:octicons-arrow-right-24: `meanflux.numerics`](api/numerics.md#upwind-operators)

-   :lucide-step-forward:{ .lg .middle } __Time steps__

    ---

    `hjb_step` takes an implicit HJB step by Newton's method, with no host
    synchronisation, and `fokker_planck_step` moves the density by the
    adjoint solve, keeping its mass and sign.

    [:octicons-arrow-right-24: `meanflux.numerics`](api/numerics.md#time-steps)

-   :lucide-sigma:{ .lg .middle } __Quadrature__

    ---

    `midpoint` integrates grid functions with the weights the scheme
    conserves, and `lower_partial_moment` gives the stockout probability
    and the expected backlog at any threshold, grid point or not.

    [:octicons-arrow-right-24: `meanflux.numerics`](api/numerics.md#quadrature)

-   :lucide-grid-3x3:{ .lg .middle } __Tridiagonal solver__

    ---

    `solve_tridiagonal` solves batches of tridiagonal systems by a hybrid
    of parallel cyclic reduction and the Thomas algorithm, in place, with
    rules for reverse mode, forward mode and `torch.func.vmap`.

    [:octicons-arrow-right-24: `meanflux.numerics`](api/numerics.md#tridiagonal-systems)

-   :lucide-gauge:{ .lg .middle } __Working precision__

    ---

    `working_dtype` raises half-precision inputs to float32 for the
    computation and rounds only the result back.

    [:octicons-arrow-right-24: `meanflux.core`](api/core.md#precision)

</div>

## Why MeanFlux

<div class="grid cards" markdown>

-   :lucide-zap:{ .lg .middle } __GPU-first__

    ---

    Every routine is batched over leading dimensions and never
    synchronises the device with the host. The tests pin the number of
    synchronisations and of tensor operations of each routine.

-   :lucide-box:{ .lg .middle } __Native PyTorch__

    ---

    A class that holds tensors is a `torch.nn.Module`, so one `.to(device)`
    moves a whole model. Functions compose with `torch.func`, and `torch`
    is the only runtime dependency.

-   :lucide-sigma:{ .lg .middle } __Differentiable__

    ---

    The linear solves have reverse- and forward-mode rules that cost one
    extra solve each. Gradients through the equilibrium itself, by
    implicit differentiation, are the next step.

-   :lucide-flask-conical:{ .lg .middle } __Verified numerics__

    ---

    Every routine is tested against a closed form or a dense reference,
    with property-based tests and `gradcheck`, at full line coverage, on
    Linux, macOS and Windows and Python 3.11 to 3.14.

-   :lucide-timer:{ .lg .middle } __Guarded speed__

    ---

    Continuous integration times every pull request against its base
    commit in alternating runs, and repeated runs give bitwise equal
    results.

</div>

## Install

MeanFlux needs Python 3.11 or newer and PyTorch 2.2 or newer. Until the
first release, install it from a clone of the repository.

=== "Windows (PowerShell)"

    ```powershell
    git clone https://github.com/navidsharifi/meanflux.git
    cd meanflux
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    ```

=== "Linux and macOS"

    ```bash
    git clone https://github.com/navidsharifi/meanflux.git
    cd meanflux
    python -m venv .venv
    source .venv/bin/activate
    ```

Then install the PyTorch build for your hardware, as the
[PyTorch selector](https://pytorch.org/get-started/locally/) lists it, and
MeanFlux itself.

=== "NVIDIA GPU (CUDA 13.2)"

    ```bash
    pip install torch --index-url https://download.pytorch.org/whl/cu132
    pip install -e .
    ```

=== "CPU only"

    ```bash
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install -e .
    ```

Contributors add the development and documentation tools with
`pip install -e ".[dev,docs]"`.

## Quick start

The example builds a distribution network, totals the demand that each
node serves, and solves the linear systems of one implicit diffusion step
for 64 scenarios and every node at once.

```python
import torch
from meanflux import Grid, SupplyNetwork, TimeGrid
from meanflux.numerics import solve_tridiagonal

device = "cuda" if torch.cuda.is_available() else "cpu"

# A factory, two warehouses and six retailers. Demand sits at the retailers.
network = SupplyNetwork.distribution([2, 3], device=device)
demand = torch.tensor([0, 0, 0, 2.0, 1.5, 1.0, 2.5, 1.0, 2.0], device=device)
total = demand
for _ in range(len(network.level_sizes) - 1):
    total = demand + network.sum_customers(total)  # 10.0 at the factory

# One implicit step of the heat equation, 64 scenarios x 9 nodes x 401 points.
grid = Grid(lower=-20.0, upper=60.0, size=401)
time_grid = TimeGrid(horizon=4.0, steps=400)
coupling = 0.5 * time_grid.step_size / grid.spacing**2
off = torch.full((64, network.num_nodes, grid.size), -coupling, device=device)
rhs = torch.rand(64, network.num_nodes, grid.size, device=device)
solution = solve_tridiagonal(off, 1.0 - 2.0 * off, off, rhs)  # (64, 9, 401)
```

## Imports

The main classes are re-exported from the package root, and functions
stay in their subpackage, as `torch.linalg.solve` does.

```python
from meanflux import Grid, SupplyNetwork, TimeGrid
from meanflux.core import working_dtype
from meanflux.numerics import solve_tridiagonal
```

An algorithm runs through `solver.solve(problem)`. The package root
holds no workflow function.

## Versioning

MeanFlux follows Semantic Versioning. During `0.x` a minor release may
change the public API and a patch release does not. A name is public when
it is listed in the `__all__` of `meanflux` or of one of its subpackages.

## Citing

The citation metadata is in
[`CITATION.cff`](https://github.com/navidsharifi/meanflux/blob/main/CITATION.cff),
which the "Cite this repository" button of GitHub turns into APA or
BibTeX.

## Contributing

The development workflow, the design rules and the pull request checklist
are in
[`CONTRIBUTING.md`](https://github.com/navidsharifi/meanflux/blob/main/CONTRIBUTING.md).

[^1]: J.-M. Lasry and P.-L. Lions (2007). Mean field games. *Japanese Journal of Mathematics*, 2(1), 229-260.
[^2]: M. Huang, R. P. Malhamé and P. E. Caines (2006). Large population stochastic dynamic games. *Communications in Information and Systems*, 6(3), 221-252.
[^3]: Y. Achdou and I. Capuzzo-Dolcetta (2010). Mean field games: numerical methods. *SIAM Journal on Numerical Analysis*, 48(3), 1136-1162.
