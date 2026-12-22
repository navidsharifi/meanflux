"""Tests for `tests/tolerances.py`, the tolerances shared by the tests."""

import math

import pytest
import torch

from tests.tolerances import confidence_band, rounding_tolerance


def test_rounding_tolerance_is_a_multiple_of_the_machine_epsilon(
    dtype: torch.dtype,
) -> None:
    assert rounding_tolerance(dtype) == 1e3 * torch.finfo(dtype).eps
    assert rounding_tolerance(dtype, multiple=4.0) == 4.0 * torch.finfo(dtype).eps


def test_band_of_one_quantity_is_the_interval_of_student() -> None:
    # Two samples have one degree of freedom, whose 97.5% quantile is
    # 12.7062, and the standard error of their mean is half their distance.
    samples = torch.tensor([1.0, 3.0], dtype=torch.float64)

    mean, width = confidence_band(samples, confidence_level=0.95)

    assert float(mean) == 2.0
    assert float(width) == pytest.approx(12.7062047, rel=1e-8)


def test_band_widens_with_the_number_of_quantities() -> None:
    # With the Bonferroni correction ten quantities at the level 0.95 are
    # each held at the level 0.995, for which Student's quantile with 4
    # degrees of freedom at 0.9975 is 5.5976.
    generator = torch.Generator().manual_seed(0)
    samples = torch.randn(5, 2, 5, dtype=torch.float64, generator=generator)

    mean, width = confidence_band(samples, confidence_level=0.95)

    error = samples.std(dim=0) / math.sqrt(5.0)
    assert mean.shape == width.shape == (2, 5)
    torch.testing.assert_close(mean, samples.mean(dim=0))
    torch.testing.assert_close(width, 5.5975684 * error, rtol=1e-7, atol=0.0)


def test_band_keeps_the_dtype_and_the_device_of_the_samples(
    device: torch.device, dtype: torch.dtype
) -> None:
    samples = torch.arange(12, dtype=dtype, device=device).reshape(4, 3) ** 2

    mean, width = confidence_band(samples)

    for tensor in (mean, width):
        assert tensor.shape == (3,)
        assert tensor.dtype == dtype
        assert tensor.device.type == device.type
    assert bool((width > 0).all())


def test_band_covers_the_mean_of_normal_samples_at_its_level() -> None:
    # 2000 experiments of 8 normal samples of 3 quantities at the level
    # 0.9. The band misses in at most a tenth of them, and for independent
    # quantities in a fraction 0.0967, about 193 experiments. The bounds
    # are four and a half standard deviations of that count on either
    # side. A band without the correction would miss in about 540.
    generator = torch.Generator().manual_seed(1)
    samples = torch.randn(2000, 8, 3, dtype=torch.float64, generator=generator)
    misses = 0
    for experiment in samples:
        mean, width = confidence_band(experiment, confidence_level=0.9)
        misses += int(bool((mean.abs() > width).any()))

    assert 134 <= misses <= 253
