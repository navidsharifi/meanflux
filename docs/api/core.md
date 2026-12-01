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

<div class="mf-figure" data-figure="network" data-src="../../assets/figures/network.json"></div>
<p class="mf-caption">Goods move from every supplier to its customers and
orders move back. Each node is sized by the total demand of the leaves it
serves, computed level by level with <code>sum_customers</code>.</p>

::: meanflux.core.network
    options:
      members:
        - SupplyNetwork

## Precision

::: meanflux.core.precision
    options:
      members:
        - working_dtype
