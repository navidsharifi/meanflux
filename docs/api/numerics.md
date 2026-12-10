---
icon: lucide/grid-3x3
---

# Numerics

`meanflux.numerics` holds the discrete operators and linear solvers that the
equilibrium solvers share. Every routine accepts leading batch dimensions,
runs on any PyTorch device, and never synchronises the device with the host.

## Upwind operators

<div class="mf-figure" data-figure="operators" data-src="../../assets/figures/operators.json"></div>
<p class="mf-caption">An Ornstein-Uhlenbeck density moves from a narrow
Gaussian at x = &minus;2 to the stationary one under implicit steps of the
transposed upwind generator. The mass h&nbsp;&Sigma;&nbsp;m stays at one
and no value turns negative on any grid. The dashed curve is the exact
density, and a finer grid shrinks the error at close to first order.
Hover for values.</p>

::: meanflux.numerics.operators
    options:
      members:
        - one_sided_differences
        - upwind_generator

## Time steps

<div class="mf-figure" data-figure="time_steps" data-src="../../assets/figures/time_steps.json"></div>
<p class="mf-caption">Newton's method inside one implicit HJB step, from
the quadratic terminal value u<sup>n+1</sup> = 0.05&nbsp;(x &minus; 5)<sup>2</sup>
on 401 points. The first chart gives the largest residual of the implicit
equation after k iterations, one line per step size. The number of correct
digits roughly doubles per iteration until rounding error, and four
iterations, the default, reach it for &Delta;t up to 0.1. The second chart
draws the iterates of the chosen step size. The Fokker-Planck step from
the converged value keeps the mass to rounding. Hover for values.</p>

::: meanflux.numerics.time_steps
    options:
      members:
        - hjb_step
        - fokker_planck_step

## Quadrature

<div class="mf-figure" data-figure="quadrature" data-src="../../assets/figures/quadrature.json"></div>
<p class="mf-caption">A Gaussian density on 13 cells of width 0.5. Drag
the threshold a. The shaded part of each cell lies below it, and the lower
panel reads P(X &le; a) on the left axis and E[(a &minus; X)<sup>+</sup>]
on the right one. Both are exact for the cell-constant density at every a,
so zero need not be a grid point. Dashed curves are the Gaussian law.</p>

::: meanflux.numerics.quadrature
    options:
      members:
        - midpoint
        - lower_partial_moment

## Tridiagonal systems

<div class="mf-figure" data-figure="tridiagonal" data-src="../../assets/figures/tridiagonal.json"></div>
<p class="mf-caption">After k levels of parallel cyclic reduction a system
of 16 unknowns couples rows i and i &plusmn; 2<sup>k</sup> only, and the
Thomas algorithm sweeps the 2<sup>k</sup> resulting systems in parallel.
The chart counts the work of one solve of 192 systems on 401 points.</p>

::: meanflux.numerics.tridiagonal
    options:
      members:
        - solve_tridiagonal
