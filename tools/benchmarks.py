"""Compare benchmark timings of a base commit and a head commit.

A shared CI runner adds noise to every timing, and the noise only ever adds
time. Within one run, the minimum over many rounds is therefore the estimate
closest to the true cost. Across runs this is not enough, because part of
the noise is a state of the whole process. With the default thresholds of
the glibc allocator, a process either keeps its freed buffers or returns
them to the operating system and takes page faults for them again in every
round, depending on its heap layout. One process in the fast state then
decides a comparison of best times (pull request #11, 2026-11-30).

The CI job therefore does three things. It fixes the allocator thresholds,
so that no run pays for page faults. It runs the two commits in alternation
several times, since the noise also drifts during a job. And this tool
calls a benchmark slower only if it is slower both in its best run and in
its median run. The best run ignores noise that adds time, the median run
ignores a single process in an unusual state, and a real regression shows
in both.

Usage::

    python -m tools.benchmarks --base base-*.json --head head-*.json \
        --max-regression 50

The files are the reports that `pytest --benchmark-json` writes, one per
run.
"""

import argparse
import json
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path


def run_minima(reports: Sequence[Path]) -> dict[str, list[float]]:
    """Return the minimum time of every benchmark in each run.

    Args:
        reports: Paths of `pytest --benchmark-json` reports, one per run.

    Returns:
        A mapping from the full name of a benchmark to its `min` statistic
        in every report that contains it, in seconds, in increasing order.
    """
    minima: dict[str, list[float]] = {}
    for report in reports:
        for benchmark in json.loads(report.read_text())["benchmarks"]:
            minima.setdefault(benchmark["fullname"], []).append(
                float(benchmark["stats"]["min"])
            )
    return {name: sorted(values) for name, values in minima.items()}


def relative_change(base: Sequence[float], head: Sequence[float]) -> float:
    """Return the relative change of a benchmark from the base to the head.

    The change is computed twice, between the best runs and between the
    median runs of the two commits, and the smaller value is returned. A
    benchmark is therefore reported as slower only by the amount by which
    it is slower in both.

    Args:
        base: Minimum time of every run of the base commit, in seconds.
        head: Minimum time of every run of the head commit, in seconds.

    Returns:
        The relative change in percent, positive when the head is slower.
    """
    best = min(head) / min(base)
    median = statistics.median(head) / statistics.median(base)
    return 100.0 * (min(best, median) - 1.0)


def regressions(
    base: dict[str, list[float]], head: dict[str, list[float]], max_regression: float
) -> dict[str, float]:
    """Return the benchmarks whose time grew by more than `max_regression`.

    Args:
        base: Per-run minima of every benchmark of the base commit.
        head: Per-run minima of every benchmark of the head commit.
        max_regression: Largest accepted relative increase, in percent.

    Returns:
        A mapping from the name of each benchmark that both commits define
        and that regressed to its relative change in percent. A benchmark
        that only one commit defines is not compared.
    """
    changes = {
        name: relative_change(base[name], head[name])
        for name in sorted(base.keys() & head.keys())
    }
    return {name: change for name, change in changes.items() if change > max_regression}


def format_table(base: dict[str, list[float]], head: dict[str, list[float]]) -> str:
    """Return a text table of the best and the median run of both commits.

    Args:
        base: Per-run minima of every benchmark of the base commit.
        head: Per-run minima of every benchmark of the head commit.

    Returns:
        One line per benchmark of the head commit, with the best and the
        median time of each commit in milliseconds and the relative change,
        or `new` when the base does not define the benchmark. A second line
        lists the minimum of every run, so that a run in an unusual state
        is visible in the log.
    """
    header = (
        f"{'base best':>10} {'base med':>10} {'head best':>10} {'head med':>10} "
        f"{'change':>8}  benchmark (ms)"
    )
    lines = [header]
    for name in sorted(head):
        if name in base:
            change = relative_change(base[name], head[name])
            cells = f"{_summary(base[name])} {_summary(head[name])} {change:+7.1f}%"
        else:
            cells = f"{'':>21} {_summary(head[name])} {'new':>8}"
        lines.append(f"{cells}  {name}")
        for side, runs in (("base", base.get(name, [])), ("head", head[name])):
            if runs:
                values = " ".join(f"{1e3 * value:.3f}" for value in runs)
                lines.append(f"{'':>54}  {side} runs: {values}")
    return "\n".join(lines)


def _summary(runs: Sequence[float]) -> str:
    """Return the best and the median run in milliseconds, as two columns."""
    return f"{1e3 * min(runs):10.3f} {1e3 * statistics.median(runs):10.3f}"


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the comparison from the command line.

    Args:
        arguments: Command-line arguments, `sys.argv[1:]` by default.

    Returns:
        The exit code, 1 when a benchmark regressed and 0 otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", nargs="*", type=Path, default=[])
    parser.add_argument("--head", nargs="+", type=Path, required=True)
    parser.add_argument("--max-regression", type=float, required=True)
    options = parser.parse_args(arguments)

    base, head = run_minima(options.base), run_minima(options.head)
    print(format_table(base, head))
    failed = regressions(base, head, options.max_regression)
    for name, change in failed.items():
        print(
            f"REGRESSION: {name} is {change:.1f}% slower than the base in its "
            f"best and in its median run (limit {options.max_regression:.0f}%)."
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
