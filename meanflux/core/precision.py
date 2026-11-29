"""Working precision shared by every numerical routine."""

import torch

__all__ = ["working_dtype"]


def working_dtype(*tensors: torch.Tensor) -> torch.dtype:
    """Return the dtype a numerical routine over `tensors` computes in.

    This is the type promotion of the dtypes of the inputs, raised to at
    least `torch.float32`. Half-precision inputs (`torch.float16`,
    `torch.bfloat16`) are therefore solved in float32 and only the result is
    rounded back, the policy `torch.autocast` applies to reductions such as
    `cumsum` and `logsumexp`. Elimination and long sums lose every
    significant digit of an 8-bit (`bfloat16`) or 11-bit (`float16`)
    significand, while computing them in float32 leaves the final rounding
    to the input dtype as the only visible error. Float32 and float64
    inputs are computed in their own precision, so the cast is a no-op that
    copies nothing.

    Args:
        *tensors: Floating-point tensors entering the computation.

    Returns:
        The promoted dtype of `tensors`, at least `torch.float32`.

    Example:
        >>> import torch
        >>> from meanflux.core import working_dtype
        >>> working_dtype(torch.ones(2, dtype=torch.bfloat16))
        torch.float32
        >>> working_dtype(torch.ones(2), torch.ones(2, dtype=torch.float64))
        torch.float64
    """
    dtype = torch.float32
    for tensor in tensors:
        dtype = torch.promote_types(dtype, tensor.dtype)
    return dtype
