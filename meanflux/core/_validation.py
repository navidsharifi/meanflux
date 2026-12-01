"""Argument checks shared by the containers and the numerical routines.

Every check here reads Python numbers or tensor metadata only, never the
values of a tensor, so none of them synchronises the device with the host.

Geometry is given as Python numbers, and tensors are rejected there on
purpose, because reading a number out of a tensor would synchronise the
device with the host. `bool` is rejected as well, although it is a
subclass of `int`, because a flag passed where a count or an index belongs
is a bug.
"""

import math

import torch

__all__ = [
    "finite_float",
    "positive_float",
    "validate_count",
    "validate_index",
    "validate_tensors",
]


def finite_float(value: object, name: str) -> float:
    """Return `value` as a float, rejecting anything but a finite real number.

    Args:
        value: The argument to check.
        name: Name of the argument, used in the error message.

    Returns:
        `value` converted to `float`.

    Raises:
        TypeError: If `value` is not a Python `int` or `float`.
        ValueError: If `value` is not finite.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"Expected {name} to be a Python real number, got {type(value).__name__}."
        )
    if not math.isfinite(value):
        raise ValueError(f"Expected {name} to be finite, got {value}.")
    return float(value)


def positive_float(value: object, name: str) -> float:
    """Return `value` as a float, rejecting anything but a finite number > 0.

    Args:
        value: The argument to check.
        name: Name of the argument, used in the error message.

    Returns:
        `value` converted to `float`.

    Raises:
        TypeError: If `value` is not a Python `int` or `float`.
        ValueError: If `value` is not finite or not positive.
    """
    number = finite_float(value, name)
    if number <= 0.0:
        raise ValueError(f"Expected {name} > 0, got {number}.")
    return number


def validate_count(value: object, name: str, *, minimum: int) -> None:
    """Check that `value` is a Python integer of at least `minimum`.

    Args:
        value: The argument to check.
        name: Name of the argument, used in the error message.
        minimum: Smallest allowed value.

    Raises:
        TypeError: If `value` is not a Python `int`.
        ValueError: If `value < minimum`.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"Expected {name} to be a Python integer, got {type(value).__name__}."
        )
    if value < minimum:
        raise ValueError(f"Expected {name} >= {minimum}, got {value}.")


def validate_index(value: object, name: str, *, size: int) -> None:
    """Check that `value` is a Python integer in `[0, size)`.

    Negative indices are rejected, because they would silently count from
    the end.

    Args:
        value: The argument to check.
        name: Name of the argument, used in the error message.
        size: Number of valid indices.

    Raises:
        TypeError: If `value` is not a Python `int`.
        ValueError: If `value` is outside `[0, size)`.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"Expected {name} to be a Python integer, got {type(value).__name__}."
        )
    if not 0 <= value < size:
        raise ValueError(f"Expected {name} in [0, {size}), got {value}.")


def validate_tensors(*tensors: torch.Tensor) -> None:
    """Check that tensors share one real floating dtype and one device.

    Args:
        *tensors: The tensor arguments of one routine, each with at least
            one dimension.

    Raises:
        TypeError: If the tensors are not real floating-point tensors of one
            dtype.
        ValueError: If the tensors are on different devices, or one of them
            has no dimension.
    """
    dtype, device = tensors[0].dtype, tensors[0].device
    if not dtype.is_floating_point:
        raise TypeError(f"Expected real floating-point tensors, got {dtype}.")
    if any(tensor.dtype != dtype for tensor in tensors):
        dtypes = sorted({str(tensor.dtype) for tensor in tensors})
        raise TypeError(f"Expected one dtype for all inputs, got {dtypes}.")
    if any(tensor.device != device for tensor in tensors):
        devices = sorted({str(tensor.device) for tensor in tensors})
        raise ValueError(f"Expected one device for all inputs, got {devices}.")
    if any(tensor.dim() == 0 for tensor in tensors):
        raise ValueError("Expected tensors of shape (*batch, n), got a scalar.")
