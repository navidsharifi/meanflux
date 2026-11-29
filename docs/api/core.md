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

## Precision

::: meanflux.core.precision
    options:
      members:
        - working_dtype
