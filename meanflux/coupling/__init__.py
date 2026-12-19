"""Couplings through which the density of the firms enters their problems.

The coupling costs act within a node. `order_flow` couples the nodes of a
supply network, carrying the orders of the customers of a node to it.
"""

from meanflux.coupling.demand import order_flow
from meanflux.coupling.local import LocalCouplingCost
from meanflux.coupling.mean_target import MeanTargetCouplingCost

__all__ = ["LocalCouplingCost", "MeanTargetCouplingCost", "order_flow"]
