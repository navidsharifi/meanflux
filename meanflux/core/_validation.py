"""Checks of the Python-number arguments of the core containers.

Tensors are rejected on purpose. Reading a number out of a tensor would
synchronise the device with the host, so grids and networks take Python
numbers only. `bool` is rejected as well, although it is a subclass of
`int`, because a flag passed where a count or an index belongs is a bug.
"""

import math

__all__ = ["finite_float", "validate_count", "validate_index"]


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
