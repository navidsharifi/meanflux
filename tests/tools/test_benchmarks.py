"""Tests for `tools.benchmarks`."""

import json
from pathlib import Path

import pytest

from tools.benchmarks import best_minimum, format_table, main, regressions


def _report(path: Path, **minima: float) -> Path:
    """Write a minimal `pytest --benchmark-json` report."""
    benchmarks = [
        {"fullname": name, "stats": {"min": minimum}}
        for name, minimum in minima.items()
    ]
    path.write_text(json.dumps({"benchmarks": benchmarks}))
    return path


def test_best_minimum_takes_the_smallest_value_over_all_reports(
    tmp_path: Path,
) -> None:
    reports = [
        _report(tmp_path / "1.json", solve=0.136, grad=0.008),
        _report(tmp_path / "2.json", solve=0.068, grad=0.009),
        _report(tmp_path / "3.json", solve=0.120),
    ]

    assert best_minimum(reports) == {"solve": 0.068, "grad": 0.008}


def test_best_minimum_of_no_report_is_empty() -> None:
    assert best_minimum([]) == {}


def test_regressions_reports_only_increases_above_the_limit() -> None:
    base = {"faster": 1.0, "same": 1.0, "slower": 1.0, "at_limit": 1.0}
    head = {"faster": 0.5, "same": 1.0, "slower": 1.6, "at_limit": 1.5}

    failed = regressions(base, head, max_regression=50.0)

    assert failed == {"slower": pytest.approx(60.0)}


def test_regressions_ignores_benchmarks_that_one_commit_lacks() -> None:
    assert regressions({"removed": 1.0}, {"added": 9.0}, max_regression=50.0) == {}


def test_format_table_marks_new_benchmarks() -> None:
    table = format_table({"old": 0.002}, {"old": 0.003, "added": 0.001})

    lines = table.splitlines()
    assert len(lines) == 3
    assert "new" in lines[1]
    assert lines[1].endswith("added")
    assert "+50.0%" in lines[2]
    assert "2.000" in lines[2]
    assert "3.000" in lines[2]


def test_main_passes_when_alternating_runs_reach_the_same_best_time(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The situation that failed a sequential comparison: one base run was
    # fast, the head run right after it was slow, with unchanged code.
    base = [
        _report(tmp_path / "b1.json", solve=0.068),
        _report(tmp_path / "b2.json", solve=0.130),
    ]
    head = [
        _report(tmp_path / "h1.json", solve=0.117),
        _report(tmp_path / "h2.json", solve=0.070),
    ]

    code = main(
        ["--base", *map(str, base), "--head", *map(str, head), "--max-regression", "50"]
    )

    assert code == 0
    assert "REGRESSION" not in capsys.readouterr().out


def test_main_fails_on_a_real_regression(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = [_report(tmp_path / "b.json", solve=0.010)]
    head = [_report(tmp_path / "h.json", solve=0.020)]

    code = main(
        ["--base", str(base[0]), "--head", str(head[0]), "--max-regression", "50"]
    )

    assert code == 1
    assert "REGRESSION: solve is 100.0% slower" in capsys.readouterr().out


def test_main_passes_without_a_base(tmp_path: Path) -> None:
    head = _report(tmp_path / "h.json", solve=0.010)

    assert main(["--head", str(head), "--max-regression", "50"]) == 0
