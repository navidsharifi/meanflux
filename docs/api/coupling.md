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
