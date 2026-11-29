"""Shared pytest fixtures for the MeanFlux test suite."""

import os

import pytest
import torch
from hypothesis import settings

FLOAT_DTYPES = (torch.float32, torch.float64)

# Property-based tests run small tensor solves whose first call pays the
# one-off kernel warm-up of PyTorch, so a per-example deadline would report
# that latency as flakiness. The `thorough` profile is for an occasional deep
# local search, selected with `HYPOTHESIS_PROFILE=thorough`.
settings.register_profile("meanflux", deadline=None, print_blob=True)
settings.register_profile(
    "thorough", parent=settings.get_profile("meanflux"), max_examples=2000
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "meanflux"))


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip tests marked `gpu` on machines without a CUDA device."""
    if torch.cuda.is_available():
        return
    skip_gpu = pytest.mark.skip(reason="no CUDA device available")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip_gpu)


@pytest.fixture(
    params=FLOAT_DTYPES, ids=lambda dtype: str(dtype).removeprefix("torch.")
)
def dtype(request: pytest.FixtureRequest) -> torch.dtype:
    """Iterate over the floating-point dtypes MeanFlux preserves end to end.

    Returns:
        One of `torch.float32` or `torch.float64`.
    """
    parameter: torch.dtype = request.param
    return parameter


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def device(request: pytest.FixtureRequest) -> torch.device:
    """Iterate over the devices every tensor routine must run on.

    The CUDA case carries the `gpu` marker, so it is skipped on machines
    without a CUDA device and can be selected with `-m gpu`.

    Returns:
        The CPU device, then the CUDA device.
    """
    return torch.device(request.param)
