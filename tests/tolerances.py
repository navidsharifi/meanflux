"""Tolerances shared by the test suite.

A test that compares two floating-point computations of the same quantity
takes its tolerance from here, so that "equal up to rounding" means the same
thing in every test file.
"""

import torch


def rounding_tolerance(dtype: torch.dtype, *, multiple: float = 1e3) -> float:
    """Return a tolerance for two results that differ by rounding only.

    Args:
        dtype: Floating-point dtype of the compared tensors.
        multiple: Number of units of machine epsilon to allow. The default
            covers a few hundred well-conditioned operations.

    Returns:
        `multiple` times the machine epsilon of `dtype`, which is about
        `2.2e-13` for `float64` and `1.2e-4` for `float32` by default.
    """
    return multiple * torch.finfo(dtype).eps
