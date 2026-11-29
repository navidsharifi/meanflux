"""Mathematical objects and policies shared by every model and solver."""

from meanflux.core.grid import Grid, TimeGrid
from meanflux.core.precision import working_dtype

__all__ = ["Grid", "TimeGrid", "working_dtype"]
