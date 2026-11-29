"""Tests for `meanflux.core.precision`."""

import torch

from meanflux.core import working_dtype


def test_float_inputs_keep_their_own_precision(dtype: torch.dtype) -> None:
    assert working_dtype(torch.ones(2, dtype=dtype)) == dtype


def test_half_precision_is_raised_to_float32(half_dtype: torch.dtype) -> None:
    assert working_dtype(torch.ones(2, dtype=half_dtype)) == torch.float32


def test_mixed_inputs_promote_to_the_widest_dtype(half_dtype: torch.dtype) -> None:
    half = torch.ones(2, dtype=half_dtype)
    single = torch.ones(2, dtype=torch.float32)
    double = torch.ones(2, dtype=torch.float64)

    assert working_dtype(half, single) == torch.float32
    assert working_dtype(single, double, half) == torch.float64


def test_no_input_gives_the_float32_floor() -> None:
    assert working_dtype() == torch.float32


def test_cast_to_the_working_dtype_copies_nothing(dtype: torch.dtype) -> None:
    values = torch.ones(3, dtype=dtype)

    assert values.to(working_dtype(values)) is values
