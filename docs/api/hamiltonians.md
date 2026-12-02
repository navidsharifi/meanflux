---
icon: lucide/trending-up
---

# Hamiltonians

`meanflux.hamiltonians` holds the Hamiltonians of the inventory control
problem. Each is a `torch.nn.Module`, so its coefficients move with `.to()`
and a coefficient given as an `nn.Parameter` can be calibrated. The base
class [`Hamiltonian`](core.md#hamiltonian) derives the numerical
Hamiltonian, the upwind drifts and the cell averages of the running cost
from the formulas of each class. The classes are also available from the
package root.

<div class="mf-figure" data-figure="hamiltonians" data-src="../../assets/figures/hamiltonians.json"></div>
<p class="mf-caption">The momentum part of <code>OrderRateHamiltonian</code>
with ordering cost 1. Above, H<sub>0</sub> and its decreasing and
increasing parts, which the Engquist-Osher scheme evaluates at the forward
difference q<sub>1</sub> (blue) and at the backward difference
q<sub>2</sub> (orange). Below, the drifts they give at
q<sub>1</sub> = q<sub>2</sub> = p. The order drift and the demand are netted
before the split, so at most one drift is active at each momentum, while a
split term by term (dashed) keeps both and adds their sum as numerical
diffusion. Choose the fill factor and the demand, and hover for values.</p>

::: meanflux.hamiltonians.quadratic
    options:
      members:
        - OrderRateHamiltonian
        - LinearQuadraticHamiltonian
