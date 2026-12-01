"""Tests for `tools.benchmarks`."""

import json
from pathlib import Path

import pytest

from tools.benchmarks import (
    format_table,
    main,
    regressions,
    relative_change,
    run_minima,
)

# Per-run minima in milliseconds from CI jobs whose pull request changed no
# numerical code. The glibc allocator put single processes in a state about
# twice as fast as the others, and a comparison of best times alone, or of
# median times alone, reported a regression above 50% in some of them.
UNCHANGED_CODE = {
    "pull request 11, forward": ([2.98, 6.20, 6.11], [5.20, 5.86, 6.35]),
    "pull request 11 rerun, forward": ([1.97, 5.75, 6.31], [5.11, 2.00, 2.03]),
    "pull request 7, large batch": ([88.69, 127.06, 84.56], [137.14, 135.47, 82.13]),
    "pull request 7, forward": ([3.52, 8.84, 6.71], [3.54, 3.59, 7.44]),
    "pull request 6, forward": ([5.88, 6.01, 2.71], [3.68, 7.26, 6.90]),
}


def _report(path: Path, **minima: float) -> Path:
    """Write a minimal `pytest --benchmark-json` report."""
    benchmarks = [
        {"fullname": name, "stats": {"min": minimum}}
        for name, minimum in minima.items()
    ]
    path.write_text(json.dumps({"benchmarks": benchmarks}))
    return path


def _reports(tmp_path: Path, prefix: str, minima: list[float]) -> list[str]:
    """Write one report per run of a benchmark named `solve`."""
    return [
        str(_report(tmp_path / f"{prefix}{index}.json", solve=minimum))
        for index, minimum in enumerate(minima)
    ]


def test_run_minima_collects_every_run_in_increasing_order(tmp_path: Path) -> None:
    reports = [
        _report(tmp_path / "1.json", solve=0.136, grad=0.008),
        _report(tmp_path / "2.json", solve=0.068, grad=0.009),
        _report(tmp_path / "3.json", solve=0.120),
    ]

    assert run_minima(reports) == {
        "solve": [0.068, 0.120, 0.136],
        "grad": [0.008, 0.009],
    }


def test_run_minima_of_no_report_is_empty() -> None:
    assert run_minima([]) == {}


def test_relative_change_of_equal_runs_is_zero() -> None:
    assert relative_change([1.0, 2.0, 3.0], [3.0, 1.0, 2.0]) == pytest.approx(0.0)


def test_relative_change_is_the_smaller_of_best_and_median_change() -> None:
    # Best run 2.0 against 1.0 (+100%), median run 6.0 against 5.0 (+20%).
    assert relative_change([1.0, 5.0, 9.0], [2.0, 6.0, 7.0]) == pytest.approx(20.0)
    # Best run 1.3 against 1.0 (+30%), median run 10.0 against 5.0 (+100%).
    assert relative_change([1.0, 5.0, 9.0], [1.3, 10.0, 11.0]) == pytest.approx(30.0)


def test_relative_change_of_a_uniform_slowdown_is_that_slowdown() -> None:
    base = [3.0, 6.0, 6.5, 7.0, 3.2]

    assert relative_change(base, [1.8 * time for time in base]) == pytest.approx(80.0)


def test_relative_change_reports_a_speedup_as_negative() -> None:
    assert relative_change([4.0, 4.2, 4.4], [2.0, 2.1, 2.2]) == pytest.approx(-50.0)


def test_relative_change_uses_the_mean_of_the_middle_runs_for_even_counts() -> None:
    # Medians 2.5 and 5.0, best runs 1.0 and 3.0.
    assert relative_change([1.0, 2.0, 3.0, 4.0], [3.0, 4.0, 6.0, 9.0]) == pytest.approx(
        100.0
    )


@pytest.mark.parametrize(
    ("base", "head"), UNCHANGED_CODE.values(), ids=UNCHANGED_CODE.keys()
)
def test_relative_change_stays_below_the_limit_on_unchanged_code(
    base: list[float], head: list[float]
) -> None:
    assert relative_change(base, head) < 50.0


def test_relative_change_sees_a_regression_behind_a_noisy_base_run() -> None:
    # Noise only adds time, so it inflates the worst run of the base. The
    # best and the median run still show the regression of 60%.
    assert relative_change([3.0, 3.0, 9.0], [4.8, 4.8, 4.8]) == pytest.approx(60.0)


def test_regressions_reports_only_increases_above_the_limit() -> None:
    base = {"faster": [1.0], "same": [1.0], "slower": [1.0], "at_limit": [1.0]}
    head = {"faster": [0.5], "same": [1.0], "slower": [1.6], "at_limit": [1.5]}

    failed = regressions(base, head, max_regression=50.0)

    assert failed == {"slower": pytest.approx(60.0)}


def test_regressions_ignores_benchmarks_that_one_commit_lacks() -> None:
    assert regressions({"removed": [1.0]}, {"added": [9.0]}, max_regression=50.0) == {}


def test_format_table_shows_best_median_change_and_every_run() -> None:
    table = format_table(
        {"old": [0.002, 0.004, 0.006]},
        {"old": [0.003, 0.005, 0.009], "added": [0.001]},
    )

    lines = table.splitlines()
    assert lines[0].split() == [
        "base",
        "best",
        "base",
        "med",
        "head",
        "best",
        "head",
        "med",
        "change",
        "benchmark",
        "(ms)",
    ]
    assert lines[1].split() == ["1.000", "1.000", "new", "added"]
    assert lines[2].split() == ["head", "runs:", "1.000"]
    assert lines[3].split() == ["2.000", "4.000", "3.000", "5.000", "+25.0%", "old"]
    assert lines[4].split() == ["base", "runs:", "2.000", "4.000", "6.000"]
    assert lines[5].split() == ["head", "runs:", "3.000", "5.000", "9.000"]
    assert len(lines) == 6


@pytest.mark.parametrize(
    ("base", "head"), UNCHANGED_CODE.values(), ids=UNCHANGED_CODE.keys()
)
def test_main_passes_on_unchanged_code(
    base: list[float],
    head: list[float],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    arguments = [
        "--base",
        *_reports(tmp_path, "base", base),
        "--head",
        *_reports(tmp_path, "head", head),
        "--max-regression",
        "50",
    ]

    assert main(arguments) == 0
    assert "REGRESSION" not in capsys.readouterr().out


def test_main_fails_when_every_run_is_slower(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    arguments = [
        "--base",
        *_reports(tmp_path, "base", [0.010, 0.011, 0.020]),
        "--head",
        *_reports(tmp_path, "head", [0.020, 0.022, 0.040]),
        "--max-regression",
        "50",
    ]

    assert main(arguments) == 1
    assert "REGRESSION: solve is 100.0% slower" in capsys.readouterr().out


def test_main_passes_without_a_base(tmp_path: Path) -> None:
    head = _report(tmp_path / "h.json", solve=0.010)

    assert main(["--head", str(head), "--max-regression", "50"]) == 0
