---
icon: lucide/grid-3x3
---

# Numerics

`meanflux.numerics` holds the discrete operators and linear solvers that the
equilibrium solvers share. Every routine accepts leading batch dimensions,
runs on any PyTorch device, and never synchronises the device with the host.

## Tridiagonal systems

::: meanflux.numerics.tridiagonal
    options:
      members:
        - solve_tridiagonal
