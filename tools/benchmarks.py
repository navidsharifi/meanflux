"""Compare benchmark timings of a base commit and a head commit.

A shared CI runner adds noise to every timing, and the noise only ever adds
time. The minimum over many rounds is therefore the estimate closest to the
true cost. The noise also drifts during a job (processor frequency, other
tenants), so a base run followed by a head run compares two different
moments as much as two commits. The CI job runs the two commits in
alternation several times, and this tool compares, for each benchmark, the
best minimum that each side reached over all of its runs.

Usage::

    python -m tools.benchmarks --base base-*.json --head head-*.json \
        --max-regression 50

The files are the reports that `pytest --benchmark-json` writes.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path


def best_minimum(reports: Sequence[Path]) -> dict[str, float]:
    """Return the smallest minimum time of every benchmark over `reports`.

    Args:
        reports: Paths of `pytest --benchmark-json` reports.

    Returns:
        A mapping from the full name of a benchmark to the smallest value of
        its `min` statistic, in seconds, over all reports that contain it.
    """
    best: dict[str, float] = {}
    for report in reports:
        for benchmark in json.loads(report.read_text())["benchmarks"]:
            name, minimum = benchmark["fullname"], float(benchmark["stats"]["min"])
            best[name] = min(minimum, best.get(name, minimum))
    return best


def regressions(
    base: dict[str, float], head: dict[str, float], max_regression: float
) -> dict[str, float]:
    """Return the benchmarks whose time grew by more than `max_regression`.

    Args:
        base: Best minimum of every benchmark of the base commit, in seconds.
        head: Best minimum of every benchmark of the head commit, in seconds.
        max_regression: Largest accepted relative increase, in percent.

    Returns:
        A mapping from the name of each benchmark that both commits define
        and that regressed to its relative increase in percent. A benchmark
        that only one commit defines is not compared.
    """
    changes = {
        name: 100.0 * (head[name] - base[name]) / base[name]
        for name in sorted(base.keys() & head.keys())
    }
    return {name: change for name, change in changes.items() if change > max_regression}


def format_table(base: dict[str, float], head: dict[str, float]) -> str:
    """Return a text table of the best minima of both commits.

    Args:
        base: Best minimum of every benchmark of the base commit, in seconds.
        head: Best minimum of every benchmark of the head commit, in seconds.

    Returns:
        One line per benchmark of the head commit, with its base time, head
        time and relative change, or `new` when the base does not define it.
    """
    lines = [f"{'base (ms)':>10} {'head (ms)':>10} {'change':>8}  benchmark"]
    for name in sorted(head):
        if name in base:
            change = 100.0 * (head[name] - base[name]) / base[name]
            cells = f"{1e3 * base[name]:10.3f} {1e3 * head[name]:10.3f} {change:+7.1f}%"
        else:
            cells = f"{'':>10} {1e3 * head[name]:10.3f} {'new':>8}"
        lines.append(f"{cells}  {name}")
    return "\n".join(lines)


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

    base, head = best_minimum(options.base), best_minimum(options.head)
    print(format_table(base, head))
    failed = regressions(base, head, options.max_regression)
    for name, change in failed.items():
        print(
            f"REGRESSION: {name} is {change:.1f}% slower than the base "
            f"(limit {options.max_regression:.0f}%)."
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
