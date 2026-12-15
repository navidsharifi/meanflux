"""Couplings through which the density of the firms enters their problems."""

from meanflux.coupling.local import LocalCouplingCost
from meanflux.coupling.mean_target import MeanTargetCouplingCost

__all__ = ["LocalCouplingCost", "MeanTargetCouplingCost"]
