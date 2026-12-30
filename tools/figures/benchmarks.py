r"""Data of the Benchmarks page.

Everything here is measured when the site is built, on the machine that
builds it, which in CI is the CPU of a GitHub-hosted Linux runner. The
workload is the shape of one implicit time step of a network solve, the
same as in `tests/benchmarks/`. The figure records

- the environment of the run,
- the median and the best time of every routine on 192 systems of 401
  points, with its exact count of tensor operations and host syncs,
- the time of every routine as the number of systems grows and as the grid
  grows, next to a Thomas solve that loops over the rows in Python,
- the tensor operations and the time of one sweep of
  `meanflux.GaussSeidelSolver` over a serial chain and over a distribution
  network as the number of nodes grows,
- on Linux, the minor page faults and the time of a tridiagonal solve and
  of a solve of `meanflux.FixedPointSolver` in fresh processes, with the
  default glibc allocator and with fixed thresholds.

The device is the CPU unless the environment variable
`MEANFLUX_BENCHMARK_DEVICE` names another one, for example `cuda`.
"""

import datetime as dt
import functools
import importlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

import meanflux
from meanflux import (
    FiniteHorizonProblem,
    FixedPointSolver,
    GaussSeidelSolver,
    Grid,
    OrderRateHamiltonian,
    SupplyNetwork,
    TimeGrid,
)
from meanflux.numerics import (
    lower_partial_moment,
    midpoint,
    one_sided_differences,
    solve_tridiagonal,
    upwind_generator,
)
from tests.oracles import solve_thomas, upwind_coefficients
from tools.figures.solvers import benchmark_problem
from tools.operations import HostSyncRecorder, OperationRecorder

__all__ = [
    "ALLOCATOR_ROUTINES",
    "DEVICE_VARIABLE",
    "NETWORKS",
    "ROUTINES",
    "THRESHOLDS",
    "allocation_sample",
    "allocator",
    "environment",
    "figure",
    "measure",
    "network_scaling",
    "scaling",
    "summary",
]

DEVICE_VARIABLE = "MEANFLUX_BENCHMARK_DEVICE"
"""Environment variable that selects the device of the measurements."""

THRESHOLDS = {
    "MALLOC_TRIM_THRESHOLD_": "1073741824",
    "MALLOC_MMAP_THRESHOLD_": "33554432",
    "MALLOC_TOP_PAD_": "268435456",
}
"""Fixed glibc allocator thresholds of the CI benchmark job (D77)."""

ROUTINES = {
    "implicit_step": "implicit upwind step",
    "solve_tridiagonal": "solve_tridiagonal",
    "thomas": "Thomas, looped over rows",
    "upwind_generator": "upwind_generator",
    "one_sided_differences": "one_sided_differences",
    "lower_partial_moment": "lower_partial_moment",
    "midpoint": "midpoint",
}
"""Every timed routine, by key, with the label the page shows."""

ALLOCATOR_ROUTINES = {
    "solve_tridiagonal": "tridiagonal",
    "fixed_point": "fixed-point",
}
"""Routines of the allocator comparison, by key, with the label the page shows."""

NETWORKS = {
    "serial": "serial chain",
    "distribution": "distribution network",
}
"""Shapes of the networks of the sweep comparison, by key, with their label."""

_ROOT = Path(__file__).resolve().parents[2]
_SYSTEMS, _SIZE = 192, 401
_STEP, _SPACING = 0.01, 0.2
_BATCHES = (1, 4, 16, 64, 192, 768, 3072, 12288)
_GRID_SIZES = (51, 101, 201, 401, 801, 1601, 3201)
_SAMPLES = 7
_SAMPLE_SECONDS = 2e-3
_ALLOCATOR_SHAPES = ((192, 401), (6400, 401))
# Scenarios, grid points and time steps of the solver benchmark, solved with
# two iterations and no host read, as there.
_ALLOCATOR_GAMES = ((64, 201, 10),)
_ALLOCATOR_ITERATIONS = 2
_ALLOCATOR_PROCESSES = 3
_ALLOCATOR_SOLVES = {"solve_tridiagonal": 40, "fixed_point": 10}
_NETWORK_NODES = (2, 4, 8, 16)
# Scenarios, grid points and time steps of the games on the networks.
_NETWORK_GAME = (4, 101, 2)
_NETWORK_SAMPLES = 3


@dataclass(frozen=True)
class _Workload:
    """Tensors of one implicit upwind step on `systems` grids of `size` points."""

    grid: Grid
    upward: torch.Tensor
    downward: torch.Tensor
    diffusion: torch.Tensor
    lower: torch.Tensor
    diagonal: torch.Tensor
    upper: torch.Tensor
    values: torch.Tensor


def _workload(systems: int, size: int, device: torch.device) -> _Workload:
    """Build the coefficients and the matrix of one implicit step."""
    grid = Grid(
        lower=-0.5 * _SPACING * (size - 1), upper=0.5 * _SPACING * (size - 1), size=size
    )
    upward, downward, diffusion = upwind_coefficients(systems, size=size, device=device)
    lower, diagonal, upper = upwind_generator(
        upward, downward, diffusion, spacing=grid.spacing
    )
    generator = torch.Generator().manual_seed(1)
    values = torch.rand(systems, size, generator=generator, dtype=torch.float64)
    return _Workload(
        grid=grid,
        upward=upward,
        downward=downward,
        diffusion=diffusion,
        lower=-_STEP * lower,
        diagonal=1.0 - _STEP * diagonal,
        upper=-_STEP * upper,
        values=values.to(device),
    )


def _calls(workload: _Workload) -> dict[str, Callable[[], Any]]:
    """Return a call of every routine of `ROUTINES` on `workload`."""
    w = workload
    spacing = w.grid.spacing

    def implicit_step() -> torch.Tensor:
        lower, diagonal, upper = upwind_generator(
            w.upward, w.downward, w.diffusion, spacing=spacing
        )
        return solve_tridiagonal(
            -_STEP * lower, 1.0 - _STEP * diagonal, -_STEP * upper, w.values
        )

    return {
        "implicit_step": implicit_step,
        "solve_tridiagonal": lambda: solve_tridiagonal(
            w.lower, w.diagonal, w.upper, w.values
        ),
        "thomas": lambda: solve_thomas(w.lower, w.diagonal, w.upper, w.values),
        "upwind_generator": lambda: upwind_generator(
            w.upward, w.downward, w.diffusion, spacing=spacing
        ),
        "one_sided_differences": lambda: one_sided_differences(
            w.values, spacing=spacing
        ),
        "lower_partial_moment": lambda: lower_partial_moment(
            w.values, 0.0, grid=w.grid, order=1
        ),
        "midpoint": lambda: midpoint(w.values, spacing=spacing),
    }


def _platform() -> str:
    """Return `sys.platform`, read when called.

    A function rather than a direct comparison, so that a type checker does
    not drop the branches of the other platforms as unreachable.
    """
    return sys.platform


def _device() -> torch.device:
    """Return the device named by `DEVICE_VARIABLE`, the CPU by default."""
    return torch.device(os.environ.get(DEVICE_VARIABLE, "cpu"))


def measure(
    function: Callable[[], Any], *, device: torch.device, samples: int = _SAMPLES
) -> dict[str, float]:
    """Time a call of `function` after warm-up.

    Each sample repeats the call until it lasts about 2 ms, so that the
    resolution of the clock does not matter, and divides by the number of
    calls. On a GPU every sample ends with a synchronisation, so the time
    includes the kernels and not only their launch.

    Args:
        function: The call to time.
        device: Device the call runs on.
        samples: Number of samples.

    Returns:
        The median and the smallest time per call of the samples, in
        seconds.
    """

    def synchronise() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(2):
        function()
    synchronise()
    start = time.perf_counter()
    function()
    synchronise()
    single = time.perf_counter() - start
    calls = max(1, min(1000, math.ceil(_SAMPLE_SECONDS / max(single, 1e-9))))
    times = []
    for _ in range(samples):
        start = time.perf_counter()
        for _ in range(calls):
            function()
        synchronise()
        times.append((time.perf_counter() - start) / calls)
    return {"median": statistics.median(times), "best": min(times)}


def summary(device: torch.device) -> list[dict[str, Any]]:
    """Time, count and check every routine on the main workload.

    Args:
        device: Device of the measurements.

    Returns:
        One row per routine of `ROUTINES`, with its median and best time in
        seconds, its number of tensor operations and its number of host
        syncs.
    """
    rows = []
    for key, call in _calls(_workload(_SYSTEMS, _SIZE, device)).items():
        with OperationRecorder() as operations:
            call()
        with HostSyncRecorder() as syncs:
            call()
        rows.append(
            {
                "key": key,
                "label": ROUTINES[key],
                **measure(call, device=device),
                "operations": len(operations.names),
                "host_syncs": len(syncs.names),
            }
        )
    return rows


def scaling(device: torch.device, *, axis: str) -> dict[str, Any]:
    """Time every routine as the batch or the grid grows.

    Args:
        device: Device of the measurements.
        axis: `"systems"` for 1 to 12288 systems of 401 points, or `"size"`
            for 192 systems of 51 to 3201 points.

    Returns:
        The values of the axis and, per routine, the median time per call at
        each of them, in seconds.

    Raises:
        ValueError: If `axis` is neither `"systems"` nor `"size"`.
    """
    if axis == "systems":
        points = [(systems, _SIZE) for systems in _BATCHES]
    elif axis == "size":
        points = [(_SYSTEMS, size) for size in _GRID_SIZES]
    else:
        raise ValueError(f"Expected axis 'systems' or 'size', got {axis!r}.")
    series: dict[str, list[float]] = {key: [] for key in ROUTINES}
    for systems, size in points:
        for key, call in _calls(_workload(systems, size, device)).items():
            series[key].append(measure(call, device=device)["median"])
    values = [systems if axis == "systems" else size for systems, size in points]
    return {
        "axis": axis,
        "values": values,
        "fixed": _SIZE if axis == "systems" else _SYSTEMS,
        "series": [
            {"key": key, "label": ROUTINES[key], "median": times}
            for key, times in series.items()
        ],
    }


def _network_problem(
    kind: str, nodes: int, device: torch.device
) -> FiniteHorizonProblem:
    """Return the order-rate game on a network of `nodes` nodes.

    A serial chain has one node per level. A distribution network has the
    root and one level with every other node. The leaves face a demand of
    one, and each scenario has its own backlog cost.
    """
    scenarios, size, steps = _NETWORK_GAME
    if kind == "serial":
        network = SupplyNetwork.serial(nodes)
    else:
        network = SupplyNetwork.distribution([nodes - 1])
    grid = Grid(lower=-6.0, upper=8.0, size=size)
    points = grid.points(dtype=torch.float64)
    density = torch.exp(-0.5 * (points - 2.0) ** 2)
    backlog = torch.linspace(1.0, 4.0, scenarios, dtype=torch.float64)
    leaves = [float(node not in network.supplier) for node in range(nodes)]
    return FiniteHorizonProblem(
        hamiltonian=OrderRateHamiltonian(
            1.0, 0.1, backlog[:, None].expand(-1, nodes), dtype=torch.float64
        ),
        grid=grid,
        time_grid=TimeGrid(horizon=1.0, steps=steps),
        demand=torch.tensor(leaves, dtype=torch.float64)[:, None],
        volatility=0.6,
        initial_density=density / midpoint(density, spacing=grid.spacing),
        network=network,
        # Every customer of a node carries an equal share of its mass, so
        # the orders that reach a node do not grow with the width.
        population_weight=1.0 / max(nodes - 1, 1) if kind == "distribution" else 1.0,
    ).to(device)


def network_scaling(device: torch.device) -> dict[str, Any]:
    """Count and time one sweep over networks of growing depth and width.

    The sweep is one iteration of `GaussSeidelSolver` around one iteration
    of `FixedPointSolver`, without a host read. It solves a level of the
    network in one call of the node solver, whatever the number of nodes of
    the level, so the operations follow the number of levels.

    Args:
        device: Device of the measurements.

    Returns:
        The numbers of nodes, the shape of the games and, per network of
        `NETWORKS`, the number of levels, the tensor operations and the
        median time of a sweep at each number of nodes, in seconds.
    """
    node_solver = FixedPointSolver(max_iter=1, tol=1e-300, check_interval=2)
    solver = GaussSeidelSolver(node_solver, max_iter=1, tol=1e-300, check_interval=2)
    series = []
    for key, label in NETWORKS.items():
        levels, operations, median = [], [], []
        for nodes in _NETWORK_NODES:
            problem = _network_problem(key, nodes, device)
            assert problem.network is not None
            with OperationRecorder() as recorder:
                solver.solve(problem)
            times = measure(
                functools.partial(solver.solve, problem),
                device=device,
                samples=_NETWORK_SAMPLES,
            )
            levels.append(len(problem.network.level_sizes))
            operations.append(len(recorder.names))
            median.append(times["median"])
        series.append(
            {
                "key": key,
                "label": label,
                "levels": levels,
                "operations": operations,
                "median": median,
            }
        )
    scenarios, size, steps = _NETWORK_GAME
    return {
        "nodes": list(_NETWORK_NODES),
        "game": {"scenarios": scenarios, "size": size, "steps": steps},
        "series": series,
    }


def _allocator_call(routine: str, shape: Sequence[int]) -> Callable[[], Any]:
    """Return a CPU call of `routine` of `ALLOCATOR_ROUTINES` on `shape`."""
    if routine == "solve_tridiagonal":
        systems, size = shape
        w = _workload(systems, size, torch.device("cpu"))
        return lambda: solve_tridiagonal(w.lower, w.diagonal, w.upper, w.values)
    if routine == "fixed_point":
        scenarios, size, steps = shape
        problem = benchmark_problem(scenarios, size=size, steps=steps)
        solver = FixedPointSolver(
            max_iter=_ALLOCATOR_ITERATIONS,
            tol=1e-300,
            check_interval=_ALLOCATOR_ITERATIONS + 1,
        )
        return lambda: solver.solve(problem)
    raise ValueError(f"Expected a routine of ALLOCATOR_ROUTINES, got {routine!r}.")


def allocation_sample(
    routine: str, shape: Sequence[int], solves: int
) -> dict[str, float]:
    """Count the page faults and time the solves of one fresh process.

    It runs in a child process started by `allocator`, so that the
    allocator settings of its environment apply from the start.

    Args:
        routine: Key of `ALLOCATOR_ROUTINES`.
        shape: Systems and unknowns of each system for `"solve_tridiagonal"`,
            or scenarios, grid points and time steps for `"fixed_point"`.
        solves: Number of timed solves, after five for warm-up.

    Returns:
        The minor page faults per solve and the median time per solve in
        milliseconds.

    Raises:
        OSError: On Windows, which has no `resource` module.
        ValueError: If `routine` is not a key of `ALLOCATOR_ROUTINES`.
    """
    if _platform() == "win32":
        raise OSError("Page faults are counted with `resource`, which Windows lacks.")
    call = _allocator_call(routine, shape)
    # Imported by name, so that type checking on Windows, where the module
    # does not exist, still covers this function.
    resource = importlib.import_module("resource")
    for _ in range(5):
        call()
    times = []
    before = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
    for _ in range(solves):
        start = time.perf_counter()
        call()
        times.append(time.perf_counter() - start)
    after = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
    return {
        "faults": (after - before) / solves,
        "milliseconds": 1e3 * statistics.median(times),
    }


def _child(routine: str, shape: Sequence[int], *, fixed: bool) -> dict[str, float]:
    """Run `allocation_sample` in a fresh Python process."""
    environment = {
        name: value for name, value in os.environ.items() if name not in THRESHOLDS
    }
    if fixed:
        environment.update(THRESHOLDS)
    script = (
        "import json\n"
        "from tools.figures.benchmarks import allocation_sample\n"
        f"sample = allocation_sample({routine!r}, {tuple(shape)!r}, "
        f"{_ALLOCATOR_SOLVES[routine]})\n"
        "print(json.dumps(sample))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    sample: dict[str, float] = json.loads(result.stdout.strip().splitlines()[-1])
    return sample


def allocator() -> dict[str, Any] | None:
    """Compare the default glibc allocator with fixed thresholds.

    Each routine and shape runs in fresh processes, the two settings in
    alternation, and the median over the processes is kept. Only Linux uses
    glibc, so on another platform nothing is measured.

    Returns:
        `None` off Linux. Otherwise the thresholds, the number of processes,
        and one row per routine, shape and setting with the number of timed
        solves, the page faults and the time per solve.
    """
    if not _platform().startswith("linux"):
        return None
    workloads = [("solve_tridiagonal", shape) for shape in _ALLOCATOR_SHAPES] + [
        ("fixed_point", shape) for shape in _ALLOCATOR_GAMES
    ]
    rows = []
    for routine, shape in workloads:
        samples: dict[bool, list[dict[str, float]]] = {False: [], True: []}
        for _ in range(_ALLOCATOR_PROCESSES):
            for fixed in (False, True):
                samples[fixed].append(_child(routine, shape, fixed=fixed))
        for fixed, runs in samples.items():
            rows.append(
                {
                    "routine": routine,
                    "label": ALLOCATOR_ROUTINES[routine],
                    "shape": list(shape),
                    "setting": "fixed" if fixed else "default",
                    "solves": _ALLOCATOR_SOLVES[routine],
                    "faults": statistics.median(run["faults"] for run in runs),
                    "milliseconds": statistics.median(
                        run["milliseconds"] for run in runs
                    ),
                }
            )
    return {
        "thresholds": THRESHOLDS,
        "processes": _ALLOCATOR_PROCESSES,
        "rows": rows,
    }


def _processor() -> str:
    """Return the model name of the processor, as precisely as available."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _commit() -> str | None:
    """Return the short hash of the checked-out commit, if git is there."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def environment(device: torch.device) -> dict[str, Any]:
    """Describe the machine and the software of the measurements.

    Args:
        device: Device of the measurements.

    Returns:
        The date, the commit, the versions of Python, PyTorch and MeanFlux,
        the operating system, the processor, the number of threads of
        PyTorch, and the device with its name.
    """
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    return {
        "date": dt.date.today().isoformat(),
        "commit": _commit(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "meanflux": meanflux.__version__,
        "system": f"{platform.system()} {platform.release()}",
        "processor": _processor(),
        "threads": torch.get_num_threads(),
        "device": str(device),
        "device_name": name,
        "dtype": "float64",
    }


def figure() -> dict[str, Any]:
    """Return the data of the Benchmarks page.

    Returns:
        The environment, the workload, the summary rows, the two scaling
        series, the sweeps over networks and the allocator comparison
        (`None` off Linux).
    """
    device = _device()
    return {
        "environment": environment(device),
        "workload": {"systems": _SYSTEMS, "size": _SIZE, "step": _STEP},
        "summary": summary(device),
        "systems": scaling(device, axis="systems"),
        "size": scaling(device, axis="size"),
        "network": network_scaling(device),
        "allocator": allocator(),
    }
