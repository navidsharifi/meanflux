"""Couplings through which the density of the firms enters their problems.

The coupling costs act within a node. `order_flow` and `fill_factor` couple
the nodes of a supply network, carrying the orders of the customers of a
node to it and the stockouts of a supplier to its customers.
"""

from meanflux.coupling.demand import order_flow
from meanflux.coupling.local import LocalCouplingCost
from meanflux.coupling.mean_target import MeanTargetCouplingCost
from meanflux.coupling.rationing import fill_factor

__all__ = ["LocalCouplingCost", "MeanTargetCouplingCost", "fill_factor", "order_flow"]
