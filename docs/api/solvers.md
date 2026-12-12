---
icon: lucide/repeat
---

# Solvers

`meanflux.solvers` holds the algorithms that compute an equilibrium. A
solver is a `torch.nn.Module` built on the base class
[`Solver`](core.md#solvers), holds Python options only, and is run with
`solver.solve(problem)`. Every solver tracks convergence per scenario, so a
batched solve returns what each scenario returns alone. The solvers are
also available from the package root.

<div class="mf-figure" data-figure="solvers" data-src="../../assets/figures/solvers.json"></div>
<p class="mf-caption"><code>FixedPointSolver</code> on the mean-target game
of the <a href="coupling.md">coupling figure</a> over the horizon 2, one
batched solve of all five weights &theta; per relaxation &omega;. Each cell
counts the iterations that bring the residual of the discrete system
below 10<sup>&minus;10</sup>, and a cross marks a solve that did not get
there in 60. The plain iteration (&omega;&nbsp;=&nbsp;1) diverges for
&theta;&nbsp;=&nbsp;&minus;2, where each firm moves strongly away from the
mean of its peers, and damping repairs it. On the right the solved mean
follows the closed form. The gap is the first-order error of the scheme at
&Delta;t&nbsp;=&nbsp;0.2 and halves when the grids are refined. Choose
&theta;, or click a row, and hover for values.</p>

## Fixed-point iteration

::: meanflux.solvers.fixed_point
    options:
      members:
        - FixedPointSolver
