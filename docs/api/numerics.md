---
icon: lucide/grid-3x3
---

# Numerics

`meanflux.numerics` holds the discrete operators and linear solvers that the
equilibrium solvers share. Every routine accepts leading batch dimensions,
runs on any PyTorch device, and never synchronises the device with the host.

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
