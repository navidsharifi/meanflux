"""Measure the tridiagonal solver at every number of reduction levels.

`solve_tridiagonal` chooses its number of reduction levels from the shape of
the batch and from the device, with two constants that were measured on one
laptop (`_SYSTEMS_PER_MULTIPROCESSOR` and `_SYSTEMS_PER_CPU_THREAD` in
`meanflux/numerics/tridiagonal.py`). This tool repeats that measurement on
the machine it runs on. For each workload it times the solve at every
number of levels and reports the fastest one, the one the rule picks, and
how much slower the rule is.

Usage::

    python -m tools.tridiagonal_levels --device cuda
    python -m tools.tridiagonal_levels --device cpu --dtype float32 --json out.json

Run it on an idle machine. Timings on a shared device mostly measure the
other load.
"""

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from meanflux.numerics.tridiagonal import _reduction_levels, _solve

# Systems and unknowns of the workloads: one system, the benchmark shape of
# a network solve, a fine grid, and two large batches.
WORKLOADS = ((1, 401), (192, 401), (192, 1601), (6400, 401), (51200, 401))


@dataclass(frozen=True)
class LevelTiming:
    """Timings of one workload at every number of reduction levels.

    Attributes:
        systems: Number of systems in the batch.
        size: Number of unknowns of each system.
        milliseconds: Best time of a solve at each number of levels, starting
            at zero levels.
        chosen: Number of levels the rule of the solver picks.
    """

    systems: int
    size: int
    milliseconds: tuple[float, ...]
    chosen: int

    @property
    def fastest(self) -> int:
        """Number of levels with the smallest time."""
        return min(range(len(self.milliseconds)), key=self.milliseconds.__getitem__)

    @property
    def excess(self) -> float:
        """Relative excess of the time of the rule over the best, in percent."""
        best = self.milliseconds[self.fastest]
        return 100.0 * (self.milliseconds[self.chosen] / best - 1.0)


def diagonally_dominant_system(
    systems: int, size: int, *, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return a random batch of systems that are diagonally dominant by rows.

    Args:
        systems: Number of systems.
        size: Number of unknowns of each system.
        device: Device of the tensors.
        dtype: Floating-point dtype of the tensors.

    Returns:
        `(lower, diagonal, upper, rhs)`, each of shape `(systems, size)`.
    """
    generator = torch.Generator().manual_seed(0)
    shape = (systems, size)
    lower = 2.0 * torch.rand(shape, generator=generator, dtype=dtype) - 1.0
    upper = 2.0 * torch.rand(shape, generator=generator, dtype=dtype) - 1.0
    diagonal = lower.abs() + upper.abs() + 1.5
    rhs = torch.randn(shape, generator=generator, dtype=dtype)
    return lower.to(device), diagonal.to(device), upper.to(device), rhs.to(device)


def time_levels(
    systems: int,
    size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    rounds: int,
    repeats: int,
) -> LevelTiming:
    """Time a solve of one workload at every number of reduction levels.

    The numbers of levels are visited in turn `repeats` times, so that a
    drift of the machine affects all of them alike, and the best of `rounds`
    solves is kept for each.

    Args:
        systems: Number of systems in the batch.
        size: Number of unknowns of each system.
        device: Device to measure on.
        dtype: Floating-point dtype of the systems.
        rounds: Number of timed solves per visit.
        repeats: Number of visits of each number of levels.

    Returns:
        The best time at each number of levels and the choice of the rule.
    """
    system = diagonally_dominant_system(systems, size, device=device, dtype=dtype)
    count = (size - 1).bit_length() + 1
    best = [float("inf")] * count
    for _ in range(repeats):
        for levels in range(count):
            _solve(*system, levels=levels)
            for _ in range(rounds):
                start = time.perf_counter()
                _solve(*system, levels=levels)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                best[levels] = min(best[levels], 1e3 * (time.perf_counter() - start))
    return LevelTiming(
        systems, size, tuple(best), _reduction_levels(size, systems, device)
    )


def format_table(timings: Sequence[LevelTiming]) -> str:
    """Return a text table with one line per workload.

    Args:
        timings: Timings of the workloads.

    Returns:
        For each workload the choice of the rule, the fastest number of
        levels, the excess of the rule in percent, and the time in
        milliseconds at each number of levels, with the choice of the rule
        in brackets.
    """
    lines = [f"{'systems':>8} {'size':>5} {'rule':>4} {'best':>4} {'excess':>7}  ms"]
    for timing in timings:
        cells = " ".join(
            f"[{value:.2f}]" if levels == timing.chosen else f"{value:.2f}"
            for levels, value in enumerate(timing.milliseconds)
        )
        lines.append(
            f"{timing.systems:8d} {timing.size:5d} {timing.chosen:4d} "
            f"{timing.fastest:4d} {timing.excess:+6.0f}%  {cells}"
        )
    return "\n".join(lines)


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the measurement from the command line.

    Args:
        arguments: Command-line arguments, `sys.argv[1:]` by default.

    Returns:
        The exit code, always 0. The tool reports and does not judge.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-systems", type=int, default=max(w[0] for w in WORKLOADS))
    parser.add_argument("--json", type=Path, default=None)
    options = parser.parse_args(arguments)

    device, dtype = torch.device(options.device), getattr(torch, options.dtype)
    timings = [
        time_levels(
            systems,
            size,
            device=device,
            dtype=dtype,
            rounds=options.rounds,
            repeats=options.repeats,
        )
        for systems, size in WORKLOADS
        if systems <= options.max_systems
    ]
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    print(f"{name}, {options.dtype}, PyTorch {torch.__version__}")
    print(format_table(timings))
    if options.json is not None:
        report = {
            "device": name,
            "dtype": options.dtype,
            "torch": torch.__version__,
            "timings": [asdict(timing) for timing in timings],
        }
        options.json.write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
