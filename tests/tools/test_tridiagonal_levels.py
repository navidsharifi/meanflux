"""Tests for `tools.tridiagonal_levels`."""

import json
from pathlib import Path

import pytest
import torch

import tools.tridiagonal_levels as levels_tool
from meanflux.numerics import solve_tridiagonal
from meanflux.numerics.tridiagonal import (
    _CAPTURED_SYSTEMS_PER_MULTIPROCESSOR,
    _SYSTEMS_PER_CPU_THREAD,
    _reduction_levels,
)
from tools.tridiagonal_levels import (
    CANDIDATE_TARGETS,
    LevelTiming,
    TargetFit,
    describe_device,
    diagonally_dominant_system,
    format_table,
    format_targets,
    main,
    required_bytes,
    target_fits,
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
    assert output[1].split()[0] == "systems"
    assert output[2].split()[:2] == ["1", "401"]
    # A blank line, then the header and one line per replayed constant.
    assert output[3] == ""
    assert len(output) == 5 + len(CANDIDATE_TARGETS)
    saved = json.loads(report.read_text())
    assert saved["device"] == {"name": "cpu", "units": torch.get_num_threads()}
    assert saved["target"] == _SYSTEMS_PER_CPU_THREAD
    assert saved["timings"][0]["systems"] == 1
    assert saved["timings"][0]["size"] == 401
    assert len(saved["timings"][0]["milliseconds"]) == 10
    assert saved["skipped"] == []
    assert [fit["target"] for fit in saved["targets"]] == list(CANDIDATE_TARGETS)


def test_main_reports_a_skipped_workload_and_goes_on(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def measure(systems: int, size: int, **options: object) -> LevelTiming | str:
        if systems > 1:
            return "skipped, ran out of memory"
        # 401 unknowns allow 0 to 9 reduction levels.
        times = tuple(float(10 - levels) for levels in range(10))
        return LevelTiming(systems, size, times, chosen=1)

    monkeypatch.setattr(levels_tool, "_measure", measure)
    report = tmp_path / "levels.json"

    main(["--max-systems", "192", "--json", str(report)])

    output = capsys.readouterr().out.splitlines()
    assert output[3].split() == ["192", "401", "skipped,", "ran", "out", "of", "memory"]
    saved = json.loads(report.read_text())
    assert [entry["systems"] for entry in saved["skipped"]] == [192, 192]
    assert len(saved["timings"]) == 1


def test_main_without_any_timing_prints_no_targets(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(levels_tool, "_measure", lambda *a, **k: "skipped, test")

    main(["--max-systems", "1"])

    assert len(capsys.readouterr().out.splitlines()) == 3


def test_required_bytes_count_the_inputs_and_the_widest_buffers() -> None:
    # 401 unknowns, fully reduced after 9 levels: two buffers of 3 x 913 rows
    # and the result, plus four inputs.
    assert required_bytes(1, 401, dtype=torch.float64) == 8 * (4 * 401 + 6 * 913 + 401)
    assert required_bytes(10, 401, dtype=torch.float32) == 10 * 4 * (
        4 * 401 + 6 * 913 + 401
    )


def test_a_workload_larger_than_the_free_memory_is_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (2**30, 6 * 2**30))

    outcome = levels_tool._measure(
        51200,
        401,
        device=torch.device("cuda"),
        dtype=torch.float64,
        rounds=1,
        repeats=1,
    )

    # 8 * 51200 * (4 * 401 + 6 * 913 + 401) bytes = 2.86 GiB.
    assert outcome == "skipped, needs 2.9 GiB and 1.0 GiB are free"


def test_a_workload_that_runs_out_of_memory_is_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    emptied: list[bool] = []

    def run_out(*args: object, **kwargs: object) -> LevelTiming:
        raise torch.cuda.OutOfMemoryError("out of memory")

    monkeypatch.setattr(levels_tool, "time_levels", run_out)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(True))

    outcome = levels_tool._measure(
        4, 9, device=torch.device("cpu"), dtype=torch.float64, rounds=1, repeats=1
    )

    assert outcome == "skipped, ran out of memory"
    assert emptied == [True]


def test_target_fits_replay_the_rule_with_other_constants() -> None:
    # 9 unknowns: 0 to 4 levels. With 4 units, a target of t systems per unit
    # asks for 4 t systems, from 2 systems: ceil(log2(2 t)) levels.
    timing = LevelTiming(
        systems=2, size=9, milliseconds=(4.0, 2.0, 1.0, 2.0, 3.0), chosen=3
    )

    fits = target_fits([timing, timing], units=4, targets=(1, 2, 8))

    assert fits == [
        TargetFit(target=1, worst=100.0, mean=100.0),
        TargetFit(target=2, worst=0.0, mean=0.0),
        TargetFit(target=8, worst=200.0, mean=200.0),
    ]


def test_target_fits_need_a_timing() -> None:
    with pytest.raises(ValueError, match="at least one timing"):
        target_fits([], units=4)


def test_format_targets_marks_the_constant_in_use() -> None:
    table = format_targets(
        [TargetFit(512, 14.0, 3.5), TargetFit(1024, 10.0, 4.0)], current=1024
    )

    assert table.splitlines() == [
        " target   worst    mean",
        "   512     +14%     +4%",
        "  1024*    +10%     +4%",
    ]


def test_cpu_description_counts_the_threads() -> None:
    assert describe_device(torch.device("cpu")) == {
        "name": "cpu",
        "units": torch.get_num_threads(),
    }


@pytest.mark.gpu
def test_gpu_description_counts_the_multiprocessors() -> None:
    description = describe_device(torch.device("cuda"))

    properties = torch.cuda.get_device_properties(0)
    assert description["units"] == properties.multi_processor_count
    assert description["capability"] == f"{properties.major}.{properties.minor}"
    assert description["memory_gib"] > 0


def test_graph_mode_needs_a_cuda_device() -> None:
    with pytest.raises(SystemExit):
        main(["--device", "cpu", "--graph"])


@pytest.mark.gpu
def test_a_captured_call_replays_the_same_work() -> None:
    system = diagonally_dominant_system(
        4, 33, device=torch.device("cuda"), dtype=torch.float64
    )
    outputs: list[torch.Tensor] = []

    replay = levels_tool.captured(lambda: outputs.append(solve_tridiagonal(*system)))
    replay()
    torch.cuda.synchronize()

    assert torch.equal(outputs[-1], solve_tridiagonal(*system))


@pytest.mark.gpu
def test_graph_mode_times_replays_and_reports_the_captured_rule(
    tmp_path: Path,
) -> None:
    report = tmp_path / "graph.json"

    main(
        [
            "--device",
            "cuda",
            "--graph",
            "--rounds",
            "1",
            "--repeats",
            "1",
            "--max-systems",
            "192",
            "--json",
            str(report),
        ]
    )

    saved = json.loads(report.read_text())
    assert saved["graph"] is True
    assert saved["target"] == _CAPTURED_SYSTEMS_PER_MULTIPROCESSOR
    device = torch.device("cuda")
    for timing in saved["timings"]:
        assert timing["chosen"] == _reduction_levels(
            timing["size"], timing["systems"], device, captured=True
        )
