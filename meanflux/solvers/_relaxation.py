"""Fixed and adaptive relaxation for density and fill factor iterations."""

import torch

from meanflux.core._validation import positive_float

_MIN_RELAXATION = 1e-2


def validate_relaxation(relaxation: float, acceleration: str | None) -> float:
    """Check both options and return the initial weight."""
    relaxation = positive_float(relaxation, "relaxation")
    if relaxation > 1.0:
        raise ValueError(f"Expected relaxation in (0, 1], got {relaxation}.")
    if acceleration is not None and not isinstance(acceleration, str):
        raise TypeError(
            "Expected acceleration to be a str or None, "
            f"got {type(acceleration).__name__}."
        )
    if acceleration not in (None, "aitken"):
        raise ValueError(
            f"Expected acceleration to be None or 'aitken', got {acceleration!r}."
        )
    return relaxation


def aitken_relaxation(
    previous: torch.Tensor, gap: torch.Tensor, relaxation: torch.Tensor
) -> torch.Tensor:
    r"""Return the relaxation of Aitken's rule per scenario.

    $-\omega \langle r, r' - r \rangle / \lVert r' - r \rVert^2$ for the gaps $r$
    before and $r'$ after a step of relaxation $\omega$, kept in
    $[10^{-2}, 1]$. Where the gap did not change the relaxation is kept. The
    bounds are applied through masks, so the derivative is that of the
    branch taken.

    Args:
        previous: Gap before the step, with the scenario axes first.
        gap: Gap after the step, of the same shape.
        relaxation: Relaxation of the step, shape `(*batch,)`.

    Returns:
        The relaxation of the next step, shape `(*batch,)`.
    """
    change = gap - previous
    dims = tuple(range(relaxation.ndim, gap.ndim))
    projection = (previous * change).sum(dim=dims)
    squared_norm = change.square().sum(dim=dims)
    moved = squared_norm > 0.0
    estimate = -relaxation * projection / torch.where(moved, squared_norm, 1.0)
    estimate = torch.where(moved, estimate, relaxation)
    return torch.where(
        estimate > 1.0,
        1.0,
        torch.where(estimate >= _MIN_RELAXATION, estimate, _MIN_RELAXATION),
    )
