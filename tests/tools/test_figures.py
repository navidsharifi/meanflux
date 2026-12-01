"""Tests for `tools.figures` and the browser code that draws its data."""

import itertools
import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from meanflux import SupplyNetwork
from tests.oracles import looped_customer_sum, node_levels
from tools.figures import (
    FIGURES,
    network,
    operators,
    quadrature,
    render,
    tridiagonal,
)
from tools.figures.__main__ import main

SCRIPT = Path(__file__).parents[2] / "docs" / "javascripts" / "figures.js"


def test_every_figure_writes_one_json_file(tmp_path: Path) -> None:
    paths = render(tmp_path)

    assert sorted(path.name for path in paths) == sorted(
        f"{name}.json" for name in FIGURES
    )
    for path in paths:
        assert isinstance(json.loads(path.read_text()), dict)


def test_render_writes_only_the_selected_figures(tmp_path: Path) -> None:
    paths = render(tmp_path / "nested", ["network"])

    assert [path.name for path in paths] == ["network.json"]
    assert sorted(item.name for item in (tmp_path / "nested").iterdir()) == [
        "network.json"
    ]


def test_render_rejects_an_unknown_figure(tmp_path: Path) -> None:
    with pytest.raises(KeyError, match="Unknown figures"):
        render(tmp_path, ["network", "heat"])


def test_command_line_writes_the_selected_figure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["tridiagonal", "--output", str(tmp_path)]) == 0

    assert (tmp_path / "tridiagonal.json").is_file()
    assert "tridiagonal.json" in capsys.readouterr().out


@pytest.mark.parametrize(
    "supplier",
    [[None, 0, 1, 2], [None, 0, 0, 1, 1, 2, 2], [1, None, 1, 0, 2, 2]],
    ids=["serial", "distribution", "relabelled"],
)
def test_network_description_matches_the_library(supplier: list[int | None]) -> None:
    built = SupplyNetwork(supplier)

    described = network.describe(built, name="test", seed=0)

    assert described["supplier"] == supplier
    assert described["level"] == node_levels(supplier)
    assert described["edge_index"] == built.edge_index.tolist()
    assert described["level_sizes"] == list(built.level_sizes)
    leaves = [node not in supplier for node in range(len(supplier))]
    assert all(
        (value > 0) == leaf
        for value, leaf in zip(described["demand"], leaves, strict=True)
    )


def test_network_totals_are_the_demand_of_the_leaves_below() -> None:
    built = SupplyNetwork.from_edges([(0, 1), (0, 2), (1, 3), (1, 4), (2, 5)])
    described = network.describe(built, name="test", seed=3)
    demand = described["demand"]

    expected = list(demand)
    for _ in range(3):
        below = looped_customer_sum(built.supplier, torch.tensor(expected))
        expected = [d + b for d, b in zip(demand, below.tolist(), strict=True)]

    assert described["total"] == pytest.approx(expected, abs=0.011)
    assert described["total"][0] == pytest.approx(sum(demand), abs=0.011)


def test_network_figure_holds_three_named_networks() -> None:
    data = network.figure()

    assert [item["name"] for item in data["networks"]] == [
        "Distribution",
        "Mixed tree",
        "Serial",
    ]


@pytest.mark.parametrize("levels", [0, 1, 2, 3])
def test_couplings_after_k_levels_reach_distance_two_to_the_k(levels: int) -> None:
    size = 16
    stride = 1 << levels

    pairs = tridiagonal.coupling(size, levels)

    expected = [
        [row, column]
        for row in range(size)
        for column in (row - stride, row + stride)
        if 0 <= column < size
    ]
    assert pairs == expected


def test_full_reduction_leaves_no_coupling() -> None:
    assert tridiagonal.coupling(16, 4) == []
    assert tridiagonal.coupling(9, 4) == []


def test_cost_counts_operations_steps_and_work() -> None:
    none = tridiagonal.cost(4, 33, 0)
    some = tridiagonal.cost(4, 33, 2)
    full = tridiagonal.cost(4, 33, 6)

    assert (none["steps"], some["steps"], full["steps"]) == (33, 9, 0)
    # 4 operations per Thomas row and 8 per reduction level, and a solve
    # with reduction levels allocates its second buffer.
    assert none["operations"] - some["operations"] == 4 * (33 - 9) - 8 * 2 - 1
    assert none["elements"] < some["elements"] < full["elements"]


def test_tridiagonal_figure_covers_every_number_of_levels() -> None:
    data = tridiagonal.figure()

    assert data["size"] == 16
    assert len(data["patterns"]) == 5
    assert [point["levels"] for point in data["cost"]["levels"]] == list(range(10))
    operations = [point["operations"] for point in data["cost"]["levels"]]
    assert operations[0] > 10 * operations[7]


def test_exact_moments_run_from_the_initial_to_the_stationary_density() -> None:
    assert operators.moments(0.0) == pytest.approx((-2.0, 0.1))
    assert operators.moments(50.0) == pytest.approx((1.0, 0.5))


def test_upwind_scheme_keeps_mass_and_positivity_on_every_grid() -> None:
    run = operators.evolve(41)

    assert run["size"] == 41
    assert run["spacing"] == pytest.approx(0.2)
    assert len(run["density"]) == len(run["error"]) == 21
    assert all(len(frame) == 41 for frame in run["density"])
    assert run["mass_drift"] < 1e-12
    assert run["minimum"] >= 0.0
    assert run["error"][0] < 1e-9


def test_upwind_error_falls_as_the_grid_is_refined() -> None:
    data = operators.figure()

    finals = [grid["error"][-1] for grid in data["grids"]]
    assert [grid["size"] for grid in data["grids"]] == [41, 81, 161]
    assert len(data["times"]) == len(data["moments"]) == 21
    assert data["times"][-1] == pytest.approx(3.0)
    # First order in space and time, still short of the asymptotic ratio 2.
    assert all(1.5 < coarse / fine < 2.5 for coarse, fine in itertools.pairwise(finals))


def test_quadrature_figure_runs_from_no_mass_to_all_of_it() -> None:
    data = quadrature.figure()

    thresholds = data["thresholds"]
    assert (thresholds["lower"], thresholds["upper"]) == (-3.25, 3.25)
    assert len(data["probability"]) == len(data["shortfall"]) == thresholds["size"]
    assert data["probability"][0] == 0.0
    assert data["probability"][-1] == pytest.approx(1.0, abs=1e-5)
    assert data["shortfall"] == sorted(data["shortfall"])
    assert data["density"][0] < max(data["density"])


def test_quadrature_figure_stays_close_to_the_gaussian_law() -> None:
    data = quadrature.figure()

    # h = 0.5 is coarse on purpose. The error is of order h^2 / 24 times
    # the second derivative of the law.
    for name in ("probability", "shortfall"):
        gaps = [
            abs(cells - exact)
            for cells, exact in zip(data[name], data[f"gaussian_{name}"], strict=True)
        ]
        assert max(gaps) < 0.02


def test_gaussian_moment_has_the_closed_form_values() -> None:
    assert quadrature.gaussian_moment(0.6, 0) == pytest.approx(0.5)
    assert quadrature.gaussian_moment(0.6, 1) == pytest.approx(
        1 / math.sqrt(2 * math.pi)
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_browser_helpers_lay_out_trees_and_sweeps(tmp_path: Path) -> None:
    data = tmp_path / "network.json"
    data.write_text(json.dumps(network.figure()))
    check = f"""
    const figures = require({json.dumps(str(SCRIPT))});
    const data = require({json.dumps(str(data))});
    const out = data.networks.map((net) => {{
      const layout = figures.treeLayout(net);
      return {{ leaves: layout.leaves, depth: layout.depth, root: layout.root,
                slot: layout.slot }};
    }});
    out.push(figures.subsystems(8, 2), figures.sweepRows(10, 2, 2));
    out.push(figures.gridPoints(-1, 1, 5), figures.gaussian(0.5, 0.5, 0.25));
    out.push([-9, -1, 0.26, 0.24, 9].map((x) => figures.nearestIndex(-1, 1, 5, x)));
    out.push([-1, 0.25, 0.4, 0.75, 2].map((a) => figures.coveredWidth(a, 0.5, 0.5)));
    console.log(JSON.stringify(out));
    """

    result = subprocess.run(
        ["node", "-e", check], capture_output=True, text=True, check=True
    )

    (
        distribution,
        mixed,
        serial,
        groups,
        rows,
        points,
        density,
        nearest,
        covered,
    ) = json.loads(result.stdout)
    assert (distribution["leaves"], distribution["depth"]) == (6, 2)
    # The root sits halfway between its first and its last customer.
    assert (
        distribution["slot"][0]
        == (distribution["slot"][1] + distribution["slot"][2]) / 2
    )
    assert sorted(distribution["slot"][3:]) == [0, 1, 2, 3, 4, 5]
    assert (mixed["leaves"], mixed["depth"], mixed["root"]) == (7, 3, 0)
    assert (serial["leaves"], serial["depth"]) == (1, 3)
    assert groups == [0, 1, 2, 3, 0, 1, 2, 3]
    assert rows == [8, 9]
    assert points == [-1.0, -0.5, 0.0, 0.5, 1.0]
    assert density == pytest.approx(1.0 / math.sqrt(2.0 * math.pi * 0.25))
    assert nearest == [0, 0, 3, 2, 4]
    assert covered == pytest.approx([0.0, 0.0, 0.15, 0.5, 0.5])


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_browser_script_is_valid_javascript() -> None:
    subprocess.run(["node", "--check", str(SCRIPT)], check=True)
