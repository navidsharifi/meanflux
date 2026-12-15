---
icon: lucide/users
---

# Coupling

`meanflux.coupling` holds the couplings through which the density of the
firms enters their own problems. A coupling cost adds $f(x, m)$ to the
running cost of the Hamiltonian, so the HJB equation of a node reads the
density of the same time. Each class is a `torch.nn.Module` built on the
base class [`CouplingCost`](core.md#coupling-cost), and is also available
from the package root.

| Class | $f(x, m)$ | Monotone when |
| --- | --- | --- |
| `MeanTargetCouplingCost` | $\tfrac{\kappa}{2} (x - \theta \bar m)^2$ | $\kappa \theta \le 0$ |
| `LocalCouplingCost` | $\lambda \, m(x)$ | $\lambda \ge 0$ |

## Mean target

<div class="mf-figure" data-figure="coupling" data-src="../../assets/figures/coupling.json"></div>
<p class="mf-caption">The exact equilibrium of the mean-target game,
<code>LinearQuadraticHamiltonian</code> with <code>MeanTargetCouplingCost</code>,
from a normal initial inventory around zero. The firms pay for the
distance to the target 2 of the Hamiltonian and to &theta; times the mean
inventory of their peers. The mean settles near the stationary mean
h&nbsp;x&#772;&nbsp;/&nbsp;(h&nbsp;+&nbsp;&kappa;(1&nbsp;&minus;&nbsp;&theta;))
(dashed) and falls before the horizon, where no terminal cost rewards
stock. A larger &theta; puts more weight on the mean of the peers and
raises the mean. This closed form is the reference the solvers are tested against.
Choose &theta; and hover for values.</p>

::: meanflux.coupling.mean_target
    options:
      members:
        - MeanTargetCouplingCost

## Local coupling

A local coupling charges a firm for the density of its peers at its own
inventory level, so the firms avoid crowded levels and the density
spreads. The pairing of two densities is $\lambda \int (m_1 - m_2)^2 \, dx$,
so the cost is strictly monotone for $\lambda > 0$ and the equilibrium is
unique[^1]. A large $\lambda$ makes the plain fixed-point iteration
oscillate. A relaxation $\omega$ below one restores convergence, and the
$\omega$ it takes shrinks as $\lambda$ grows and as the grid is refined.

<div class="mf-figure" data-figure="coupling-congestion" data-src="../../assets/figures/coupling.json"></div>
<p class="mf-caption">The order-rate game of the proposal with
<code>LocalCouplingCost</code>, one batched solve of
<code>FixedPointSolver</code> for all congestion costs &lambda;, computed
with MeanFlux at build time. On the left the density at time t, with the
backlog region shaded, and on the right the stockout probability
&pi;(t)&nbsp;=&nbsp;P(X<sub>t</sub>&nbsp;&lt;&nbsp;0). A larger &lambda;
flattens the density, which moves mass into backlog and raises the
stockout probability at every time after the start. Choose &lambda;, play
the animation, and hover over the right panel to move in time.</p>

::: meanflux.coupling.local
    options:
      members:
        - LocalCouplingCost

[^1]: J.-M. Lasry and P.-L. Lions (2007). Mean field games. *Japanese Journal of Mathematics*, 2(1), 229-260.
