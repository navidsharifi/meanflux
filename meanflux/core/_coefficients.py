"""Registration and checks of the tensors that define a model.

Hamiltonians and problems hold their coefficients in the same way. A tensor
is registered as it is given, as a parameter when it is an `nn.Parameter`,
so that `module.parameters()` is the set a calibration optimises. A Python
number becomes a buffer. The checks of dtype and device read metadata only.
The checks of values read the device, so callers run them only when asked
(`validate=True`, lesson L16 of Optora), and write them so that `nan` fails
(lesson L17).
"""

from collections.abc import Mapping

import torch
from torch import nn

from meanflux.core._validation import finite_float

__all__ = ["check_dtype_and_device", "check_values", "register_coefficient"]


def register_coefficient(
    module: nn.Module,
    name: str,
    value: torch.Tensor | float,
    *,
    device: torch.device | str | None,
    dtype: torch.dtype | None,
) -> None:
    """Register a coefficient of `module` as a parameter, a buffer or a new buffer.

    Args:
        module: Module that owns the coefficient.
        name: Attribute name of the coefficient.
        value: A tensor, registered as it is, or a real Python number.
        device: Device of a coefficient given as a Python number.
        dtype: Dtype of a coefficient given as a Python number, the default
            dtype of PyTorch when `None`.

    Raises:
        TypeError: If `value` is neither a tensor nor a real number.
        ValueError: If a Python number is not finite.
    """
    if isinstance(value, nn.Parameter):
        module.register_parameter(name, value)
        return
    if not isinstance(value, torch.Tensor):
        value = torch.tensor(finite_float(value, name), dtype=dtype, device=device)
    module.register_buffer(name, value)


def check_dtype_and_device(tensors: Mapping[str, torch.Tensor]) -> None:
    """Check that tensors share one real floating dtype and one device.

    Args:
        tensors: The tensors of one model, by name.

    Raises:
        TypeError: If the tensors are not real floating-point tensors of one
            dtype.
        ValueError: If they are on different devices.
    """
    values = list(tensors.values())
    dtypes = {tensor.dtype for tensor in values}
    if len(dtypes) != 1 or not values[0].dtype.is_floating_point:
        found = sorted(str(dtype) for dtype in dtypes)
        raise TypeError(
            f"Expected real floating-point tensors of one dtype, got {found}."
        )
    devices = {tensor.device for tensor in values}
    if len(devices) != 1:
        found = sorted(str(device) for device in devices)
        raise ValueError(f"Expected tensors on one device, got {found}.")


def check_values(
    tensors: Mapping[str, torch.Tensor],
    *,
    positive: tuple[str, ...] = (),
    nonnegative: tuple[str, ...] = (),
    finite: tuple[str, ...] = (),
) -> None:
    """Check that tensors are finite and in range, reading their values.

    Each check synchronises the device with the host.

    Args:
        tensors: The tensors of one model, by name.
        positive: Names of the tensors that must be positive.
        nonnegative: Names of the tensors that must be nonnegative.
        finite: Names of the tensors that must only be finite.

    Raises:
        ValueError: If a value is out of range, infinite or `nan`.
    """
    for names, lower, requirement in (
        (positive, torch.gt, "finite and positive"),
        (nonnegative, torch.ge, "finite and nonnegative"),
        (finite, None, "finite"),
    ):
        for name in names:
            tensor = tensors[name]
            valid = torch.isfinite(tensor)
            if lower is not None:
                valid = valid & lower(tensor, 0)
            if not bool(valid.all()):
                raise ValueError(f"Expected {name} to be {requirement}.")
