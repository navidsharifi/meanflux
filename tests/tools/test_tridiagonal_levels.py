"""Tests for `tools.tridiagonal_levels`."""

import json
from pathlib import Path

import pytest
import torch

from meanflux.numerics import solve_tridiagonal
from tools.tridiagonal_levels import (
    LevelTiming,
    diagonally_dominant_system,
    format_table,
    main,
    time_levels,
)


def test_level_timing_reports_the_fastest_level_and_the_excess_of_the_rule() -> None:
    timing = LevelTiming(
        systems=4, size=9, milliseconds=(4.0, 2.0, 1.0, 1.5, 3.0), chosen=3
    )

    assert timing.fastest == 2
    assert timing.excess == pytest.approx(50.0)


def test_level_timing_has_no_excess_when_the_rule_is_the_fastest() -> None:
    timing = LevelTiming(systems=4, size=3, milliseconds=(2.0, 1.0, 3.0), chosen=1)

    assert timing.excess == 0.0


def test_generated_systems_are_diagonally_dominant_and_solvable(
    device: torch.device, dtype: torch.dtype
) -> None:
    lower, diagonal, upper, rhs = diagonally_dominant_system(
        5, 17, device=device, dtype=dtype
    )

    assert diagonal.shape == (5, 17)
    assert diagonal.dtype == dtype
    assert diagonal.device.type == device.type
    assert bool((diagonal > lower.abs() + upper.abs()).all())
    assert bool(torch.isfinite(solve_tridiagonal(lower, diagonal, upper, rhs)).all())


def test_time_levels_measures_every_number_of_levels(device: torch.device) -> None:
    timing = time_levels(3, 9, device=device, dtype=torch.float64, rounds=1, repeats=1)

    # A system of 9 unknowns is fully reduced after 4 levels.
    assert len(timing.milliseconds) == 5
    assert all(0.0 < value < float("inf") for value in timing.milliseconds)
    assert 0 <= timing.chosen <= 4
    assert timing.milliseconds[timing.fastest] == min(timing.milliseconds)


def test_format_table_marks_the_choice_of_the_rule() -> None:
    table = format_table(
        [LevelTiming(systems=4, size=3, milliseconds=(2.0, 1.0, 3.0), chosen=2)]
    )

    lines = table.splitlines()
    assert lines[0].split() == ["systems", "size", "rule", "best", "excess", "ms"]
    assert lines[1].split() == ["4", "3", "2", "1", "+200%", "2.00", "1.00", "[3.00]"]


def test_main_prints_a_table_and_writes_a_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = tmp_path / "levels.json"

    code = main(
        [
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--rounds",
            "1",
            "--repeats",
            "1",
            "--max-systems",
            "1",
            "--json",
            str(report),
        ]
    )

    assert code == 0
    output = capsys.readouterr().out.splitlines()
    assert output[0].startswith("cpu, float32, PyTorch")
    assert len(output) == 3
    saved = json.loads(report.read_text())
    assert saved["device"] == "cpu"
    assert saved["timings"][0]["systems"] == 1
    assert saved["timings"][0]["size"] == 401
    assert len(saved["timings"][0]["milliseconds"]) == 10
