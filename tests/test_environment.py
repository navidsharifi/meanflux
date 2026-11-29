"""Tests for the shared fixtures and the PyTorch installation they rely on."""

import tomllib
from pathlib import Path

import torch

PYPROJECT = Path(__file__).parent.parent / "pyproject.toml"


def _release(version: str) -> tuple[int, ...]:
    """Return the numeric release segment of a version string."""
    return tuple(int(part) for part in version.split("+")[0].split(".")[:2])


def test_installed_torch_meets_the_declared_floor() -> None:
    dependencies = tomllib.loads(PYPROJECT.read_text())["project"]["dependencies"]
    (floor,) = (
        spec.removeprefix("torch>=") for spec in dependencies if "torch" in spec
    )
    assert _release(torch.__version__) >= _release(floor)


def test_fixtures_build_tensors_on_every_device_and_dtype(
    device: torch.device, dtype: torch.dtype
) -> None:
    values = torch.linspace(0.0, 1.0, 5, device=device, dtype=dtype)
    assert values.device.type == device.type
    assert values.dtype == dtype
    assert torch.equal(values.cumsum(0)[-1:], values.sum(0, keepdim=True))
