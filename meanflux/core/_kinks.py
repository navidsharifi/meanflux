r"""Positive and negative parts with a fixed derivative at the kink.

$x^+ = \max(x, 0)$ and $x^- = \max(-x, 0)$ have no derivative at zero, and
`torch.clamp` and `torch.relu` pick a subgradient there that has changed
between versions of PyTorch (lesson L18 of `progress/optora_lessons.md`).
These functions use `torch.where` with an explicit mask, so the derivative
at zero is zero, on every version.
"""

import torch

__all__ = ["negative_part", "positive_part"]


def positive_part(value: torch.Tensor) -> torch.Tensor:
    r"""Return $x^+ = \max(x, 0)$, with derivative 0 at $x = 0$."""
    return torch.where(value > 0, value, value.new_zeros(()))


def negative_part(value: torch.Tensor) -> torch.Tensor:
    r"""Return $x^- = \max(-x, 0)$, with derivative 0 at $x = 0$."""
    return torch.where(value < 0, -value, value.new_zeros(()))
