"""Measure the tridiagonal solver at every number of reduction levels.

`solve_tridiagonal` chooses its number of reduction levels from the shape of
the batch and from the device, with constants measured on a laptop and on
a Tesla T4 (`_SYSTEMS_PER_MULTIPROCESSOR`, `_SYSTEMS_PER_CPU_THREAD` and
`_CAPTURED_SYSTEMS_PER_MULTIPROCESSOR` in
`meanflux/numerics/tridiagonal.py`). This tool repeats that measurement on
the machine it runs on. For each workload it times the solve at every
number of levels and reports the fastest one, the one the rule picks, and
how much slower the rule is. It then replays the rule with other values of
the constant on the same timings, so one run shows whether the constant
should change on that device.

With `--graph` every solve is captured in a CUDA graph and the replays are
timed, which is how a solve inside a captured time step runs. The solver
then uses its constant for captured solves.

Each workload is printed as soon as it is measured. On a GPU, a workload
whose solve needs more memory than is free is skipped with a message, and
the cache of PyTorch's allocator is emptied between numbers of levels,
whose buffers differ in size.

Usage::

    python -m tools.tridiagonal_levels --device cuda
    python -m tools.tridiagonal_levels --device cuda --graph
    python -m tools.tridiagonal_levels --device cpu --dtype float32 --json out.json

On a data-centre GPU, for example a Google Colab runtime with an A100 (issue
#5), in a notebook cell::

    !git clone https://github.com/navidsharifi/meanflux.git
    %cd meanflux
    !pip install -e .
    !python -m tools.tridiagonal_levels --device cuda --json f64.json
    !python -m tools.tridiagonal_levels --device cuda --dtype float32 --json f32.json
    !python -m tools.tridiagonal_levels --device cuda --graph --json graph.json

Run it on an idle machine. Timings on a shared device mostly measure the
other load.
"""

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from meanflux.numerics.tridiagonal import (
    _CAPTURED_SYSTEMS_PER_MULTIPROCESSOR,
    _SYSTEMS_PER_CPU_THREAD,
    _SYSTEMS_PER_MULTIPROCESSOR,
    _levels_for_target,
    _reduction_levels,
    _solve,
    _working_elements,
)

# Systems and unknowns of the workloads: one system, the benchmark shape of
# a network solve, a fine grid, and two large batches.
WORKLOADS = ((1, 401), (192, 401), (192, 1601), (6400, 401), (51200, 401))

# Values of the constant of the rule, in systems per streaming
# multiprocessor or per CPU thread, that the timings are replayed with.
CANDIDATE_TARGETS = (64, 128, 256, 512, 1024, 2048, 4096, 8192)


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
        return self.excess_at(self.chosen)

    def excess_at(self, levels: int) -> float:
        """Relative excess of the time at `levels` over the best, in percent."""
        best = self.milliseconds[self.fastest]
        return 100.0 * (self.milliseconds[levels] / best - 1.0)


@dataclass(frozen=True)
class TargetFit:
    """How well the rule does with one value of its constant.

    Attributes:
        target: Systems per streaming multiprocessor or per CPU thread.
        worst: Largest excess over the best level count, in percent.
        mean: Mean excess over the workloads, in percent.
    """

    target: int
    worst: float
    mean: float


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


def required_bytes(systems: int, size: int, *, dtype: torch.dtype) -> int:
    """Return the memory a workload needs at its most expensive level count.

    Args:
        systems: Number of systems.
        size: Number of unknowns of each system.
        dtype: Floating-point dtype of the systems.

    Returns:
        The bytes of the four inputs plus the working memory of the solve
        with the most reduction levels, which has the widest buffers.
    """
    itemsize = torch.empty((), dtype=dtype).element_size()
    full = (size - 1).bit_length()
    working = max(_working_elements(size, levels) for levels in range(full + 1))
    return itemsize * systems * (4 * size + working)


def captured(call: Callable[[], object]) -> Callable[[], None]:
    """Capture `call` in a CUDA graph and return the replay.

    The call runs three times on a side stream first, as PyTorch asks
    before a capture, so that lazy initialisation happens outside the
    graph.

    Args:
        call: Work on the current CUDA device, with fixed inputs.

    Returns:
        A function that replays the captured work.
    """
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    return graph.replay


def time_levels(
    systems: int,
    size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    rounds: int,
    repeats: int,
    graph: bool = False,
) -> LevelTiming:
    """Time a solve of one workload at every number of reduction levels.

    The numbers of levels are visited in turn `repeats` times, so that a
    drift of the machine affects all of them alike, and the best of `rounds`
    solves is kept for each. On a GPU the allocator cache is emptied before
    each visit, outside the timed solves.

    Args:
        systems: Number of systems in the batch.
        size: Number of unknowns of each system.
        device: Device to measure on.
        dtype: Floating-point dtype of the systems.
        rounds: Number of timed solves per visit.
        repeats: Number of visits of each number of levels.
        graph: Time replays of a CUDA graph of the solve instead of eager
            solves.

    Returns:
        The best time at each number of levels and the choice of the rule.
    """
    system = diagonally_dominant_system(systems, size, device=device, dtype=dtype)
    count = (size - 1).bit_length() + 1
    best = [float("inf")] * count
    for _ in range(repeats):
        for levels in range(count):
            if device.type == "cuda":
                torch.cuda.empty_cache()

            def solve(levels: int = levels) -> object:
                return _solve(*system, levels=levels)

            run = captured(solve) if graph else solve
            run()
            for _ in range(rounds):
                start = time.perf_counter()
                run()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                best[levels] = min(best[levels], 1e3 * (time.perf_counter() - start))
            del run
    chosen = _reduction_levels(size, systems, device, captured=graph)
    return LevelTiming(systems, size, tuple(best), chosen)


def target_fits(
    timings: Sequence[LevelTiming],
    units: int,
    targets: Sequence[int] = CANDIDATE_TARGETS,
) -> list[TargetFit]:
    """Replay the rule with other values of its constant on measured timings.

    Args:
        timings: Timings of the workloads.
        units: Streaming multiprocessors of the GPU, or threads of the CPU.
        targets: Values of the constant to replay.

    Returns:
        For each value, the worst and the mean excess over the workloads.

    Raises:
        ValueError: If `timings` is empty.
    """
    if not timings:
        raise ValueError("Expected at least one timing.")
    fits = []
    for target in targets:
        excesses = [
            timing.excess_at(
                _levels_for_target(timing.size, timing.systems, target * units)
            )
            for timing in timings
        ]
        fits.append(TargetFit(target, max(excesses), sum(excesses) / len(excesses)))
    return fits


def format_header() -> str:
    """Return the header of the table of workloads."""
    return f"{'systems':>8} {'size':>5} {'rule':>4} {'best':>4} {'excess':>7}  ms"


def format_row(timing: LevelTiming) -> str:
    """Return the line of one workload, the choice of the rule in brackets."""
    cells = " ".join(
        f"[{value:.2f}]" if levels == timing.chosen else f"{value:.2f}"
        for levels, value in enumerate(timing.milliseconds)
    )
    return (
        f"{timing.systems:8d} {timing.size:5d} {timing.chosen:4d} "
        f"{timing.fastest:4d} {timing.excess:+6.0f}%  {cells}"
    )


def format_table(timings: Sequence[LevelTiming]) -> str:
    """Return a text table with one line per workload.

    Args:
        timings: Timings of the workloads.

    Returns:
        The header and one line per workload with the choice of the rule,
        the fastest number of levels, the excess of the rule in percent, and
        the time in milliseconds at each number of levels, with the choice of
        the rule in brackets.
    """
    return "\n".join([format_header(), *(format_row(timing) for timing in timings)])


def format_targets(fits: Sequence[TargetFit], current: int) -> str:
    """Return a text table of the replayed values of the constant.

    Args:
        fits: Results of `target_fits`.
        current: The value the solver uses, marked with an asterisk.

    Returns:
        One line per value with its worst and mean excess.
    """
    lines = [f"{'target':>7} {'worst':>7} {'mean':>7}"]
    for fit in fits:
        mark = "*" if fit.target == current else " "
        lines.append(f"{fit.target:6d}{mark} {fit.worst:+6.0f}% {fit.mean:+6.0f}%")
    return "\n".join(lines)


def describe_device(device: torch.device) -> dict[str, Any]:
    """Describe the device, with the number of units the rule counts.

    Args:
        device: The device of the measurement.

    Returns:
        Its name and its units (streaming multiprocessors or CPU threads),
        and on a GPU its compute capability and memory.
    """
    if device.type != "cuda":
        return {"name": "cpu", "units": torch.get_num_threads()}
    properties = torch.cuda.get_device_properties(device)
    return {
        "name": properties.name,
        "units": properties.multi_processor_count,
        "capability": f"{properties.major}.{properties.minor}",
        "memory_gib": round(properties.total_memory / 2**30, 1),
    }


def _measure(
    systems: int,
    size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    rounds: int,
    repeats: int,
    graph: bool = False,
) -> LevelTiming | str:
    """Time one workload, or return why it was skipped."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info(device)[0]
        needed = required_bytes(systems, size, dtype=dtype)
        if needed > free:
            return (
                f"skipped, needs {needed / 2**30:.1f} GiB "
                f"and {free / 2**30:.1f} GiB are free"
            )
    try:
        return time_levels(
            systems,
            size,
            device=device,
            dtype=dtype,
            rounds=rounds,
            repeats=repeats,
            graph=graph,
        )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return "skipped, ran out of memory"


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
    parser.add_argument("--graph", action="store_true")
    options = parser.parse_args(arguments)

    device, dtype = torch.device(options.device), getattr(torch, options.dtype)
    if options.graph and device.type != "cuda":
        parser.error("--graph needs a CUDA device.")
    hardware = describe_device(device)
    mode = ", CUDA graph" if options.graph else ""
    print(f"{hardware['name']}, {options.dtype}{mode}, PyTorch {torch.__version__}")
    print(format_header(), flush=True)
    timings, skipped = [], []
    for systems, size in WORKLOADS:
        if systems > options.max_systems:
            continue
        outcome = _measure(
            systems,
            size,
            device=device,
            dtype=dtype,
            rounds=options.rounds,
            repeats=options.repeats,
            graph=options.graph,
        )
        if isinstance(outcome, str):
            skipped.append({"systems": systems, "size": size, "reason": outcome})
            print(f"{systems:8d} {size:5d}  {outcome}", flush=True)
        else:
            timings.append(outcome)
            print(format_row(outcome), flush=True)
    if device.type != "cuda":
        current = _SYSTEMS_PER_CPU_THREAD
    elif options.graph:
        current = _CAPTURED_SYSTEMS_PER_MULTIPROCESSOR
    else:
        current = _SYSTEMS_PER_MULTIPROCESSOR
    fits = target_fits(timings, hardware["units"]) if timings else []
    if fits:
        print()
        print(format_targets(fits, current))
    if options.json is not None:
        report = {
            "device": hardware,
            "dtype": options.dtype,
            "graph": options.graph,
            "torch": torch.__version__,
            "target": current,
            "timings": [asdict(timing) for timing in timings],
            "skipped": skipped,
            "targets": [asdict(fit) for fit in fits],
        }
        options.json.write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
