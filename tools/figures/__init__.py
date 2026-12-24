"""Data of the interactive figures on the documentation site.

Every figure on the site is drawn in the browser by
`docs/javascripts/figures.js` from a JSON file that this package writes. The
data comes from running MeanFlux itself, so no number on a figure is typed
in by hand. The drawing follows the colour scheme of the page through the
CSS variables of the site, so one data file serves the light and the dark
scheme, and the figures respond to the reader.

Run it once before building the site. The files go to
`docs/assets/figures/`, which git ignores.

Usage::

    python -m tools.figures
    python -m tools.figures --output site-data/ network
"""

import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from tools.figures import (
    benchmarks,
    boundary_density,
    continuation,
    coupling,
    ergodic,
    gauss_seidel,
    hamiltonians,
    network,
    operators,
    quadrature,
    solvers,
    time_steps,
    tridiagonal,
)

__all__ = ["FIGURES", "OUTPUT", "render"]

OUTPUT = Path("docs/assets/figures")
"""Directory the site reads the figure data from."""

FIGURES: dict[str, Callable[[], dict[str, Any]]] = {
    "benchmarks": benchmarks.figure,
    "boundary_density": boundary_density.figure,
    "continuation": continuation.figure,
    "coupling": coupling.figure,
    "ergodic": ergodic.figure,
    "gauss_seidel": gauss_seidel.figure,
    "hamiltonians": hamiltonians.figure,
    "network": network.figure,
    "operators": operators.figure,
    "quadrature": quadrature.figure,
    "solvers": solvers.figure,
    "time_steps": time_steps.figure,
    "tridiagonal": tridiagonal.figure,
}
"""Every figure of the site, by name, with the function that computes its data."""


def render(output: Path = OUTPUT, names: Iterable[str] | None = None) -> list[Path]:
    """Compute the data of the figures and write one JSON file per figure.

    Args:
        output: Directory to write to, created if needed.
        names: Figures to render, all of them by default.

    Returns:
        The paths of the written files.

    Raises:
        KeyError: If a name is not a figure of the site.
    """
    selected = list(FIGURES) if names is None else list(names)
    unknown = sorted(set(selected) - set(FIGURES))
    if unknown:
        raise KeyError(
            f"Unknown figures {unknown}, expected some of {sorted(FIGURES)}."
        )
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in selected:
        path = output / f"{name}.json"
        path.write_text(json.dumps(FIGURES[name](), separators=(",", ":")))
        paths.append(path)
    return paths
