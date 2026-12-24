"""Tests for `tools.figures` and the browser code that draws its data."""

import itertools
import json
import math
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

import meanflux
from meanflux import ErgodicSolver, GaussSeidelSolver, SupplyNetwork
from meanflux.coupling import fill_factor, order_flow
from meanflux.numerics import lower_partial_moment
from tests.instances import (
    CONGESTION,
    NEWSVENDOR_NODES,
    SATURATING_TARGET_GAME,
    UPPER_END,
    newsvendor_problem,
    saturating_target_problem,
)
from tests.oracles import (
    looped_customer_sum,
    newsvendor_stockout_probability,
    node_levels,
    saturating_target_at_mean,
    saturating_target_equilibria,
    saturating_target_folds,
)
from tools.figures import (
    FIGURES,
    benchmarks,
    boundary_density,
    continuation,
    coupling,
    ergodic,
    gauss_seidel,
    hamiltonians,
    network,
    operators,
    quadrature,
    render,
    solvers,
    time_steps,
    tridiagonal,
)
from tools.figures.__main__ import main

SCRIPT = Path(__file__).parents[2] / "docs" / "javascripts" / "figures.js"
# The residual figure after one iteration only, for the tests that do not
# read it.
ONE_ITERATION = {"NewtonSolver": (1,), "FixedPointSolver": (1,)}
CPU = torch.device("cpu")
SMALL_GAME = replace(CONGESTION, coupling=1.0)
SMALL_COST_PAIRS = ((0.1, 1.9), (1.0, 1.0), (1.5, 0.5))
SMALL_ERGODIC = {
    "_GAME": SMALL_GAME,
    "_HORIZONS": (1.0, 2.0),
    "_STEPS_PER_UNIT": 4,
    "_SIZES": (101, 201),
    "_COST_PAIRS": SMALL_COST_PAIRS,
    "_NEWSVENDOR_SIZE": 73,
    "_NEWSVENDOR_SIZES": (73, 145),
}
"""Two short horizons of the long-horizon figure on the coarse test grid, two
grids of the convergence figure, and three cost pairs on two grids of the
newsvendor figure."""
SMALL_CONTINUATION = {"_TARGETS": (-4.0, 4.0, 9), "_SIZE": 81, "_CURVE_POINTS": 41}
"""Nine targets of the continuation figure on a coarse grid, one unit apart,
so that the folds near 2.76 lie between two of them."""
SMALL_GAUSS_SEIDEL = {"_GRID": (-8.0, 10.0, 73)}
"""The network of the sweep figure on a coarse grid."""


@pytest.fixture
def small_benchmarks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shrink the workload of the Benchmarks page to a few milliseconds."""
    smaller = {
        "_SYSTEMS": 4,
        "_SIZE": 17,
        "_BATCHES": (1, 3),
        "_GRID_SIZES": (9, 17),
        "_SAMPLES": 2,
        "_SAMPLE_SECONDS": 1e-4,
        "_ALLOCATOR_SHAPES": ((4, 17),),
        "_ALLOCATOR_GAMES": ((3, 17, 2),),
        "_ALLOCATOR_PROCESSES": 1,
        "_ALLOCATOR_SOLVES": {"solve_tridiagonal": 2, "fixed_point": 1},
        "_NETWORK_NODES": (2, 3, 5),
        "_NETWORK_GAME": (2, 17, 2),
        "_NETWORK_SAMPLES": 2,
    }
    for name, value in smaller.items():
        monkeypatch.setattr(benchmarks, name, value)


@pytest.mark.usefixtures("small_benchmarks")
def test_every_figure_writes_one_json_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The sweeps over chunk sizes and grids are checked by their own tests.
    monkeypatch.setattr(solvers, "_CHUNK_SIZES", (64,))
    monkeypatch.setattr(solvers, "_REFINEMENTS", ((71, 10),))
    monkeypatch.setattr(solvers, "_RESIDUAL_COUNTS", ONE_ITERATION)
    monkeypatch.setattr(coupling, "_CONGESTION_GAME", CONGESTION)
    monkeypatch.setattr(coupling, "_CONGESTION_COSTS", (2.0,))
    for name, value in SMALL_ERGODIC.items():
        monkeypatch.setattr(ergodic, name, value)
    for name, value in SMALL_CONTINUATION.items():
        monkeypatch.setattr(continuation, name, value)
    for name, value in SMALL_GAUSS_SEIDEL.items():
        monkeypatch.setattr(gauss_seidel, name, value)
    # The docs workflow installs the `docs` extra only, so no figure may
    # import SciPy, which the oracles of `tests/oracles.py` import lazily.
    monkeypatch.setitem(sys.modules, "scipy", None)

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


def test_hamiltonian_parts_add_up_to_the_momentum_part() -> None:
    data = hamiltonians.figure()

    assert len(data["cases"]) == len(data["fills"]) * len(data["demands"])
    for case in data["cases"].values():
        total = [
            down + up
            for down, up in zip(case["decreasing"], case["increasing"], strict=True)
        ]
        assert total == pytest.approx(case["hamiltonian"], abs=2e-4)


@pytest.mark.parametrize("demand", [0.5, 1.0, 2.0])
def test_hamiltonian_drifts_without_fill_follow_the_demand(demand: float) -> None:
    case = hamiltonians.splitting(0.0, demand)

    assert not any(case["upward"])
    assert case["downward"] == pytest.approx([demand] * len(case["downward"]))


def test_netted_drifts_never_exceed_the_rates_of_a_split() -> None:
    case = hamiltonians.splitting(0.6, 1.0)

    for up, down, orders in zip(
        case["upward"], case["downward"], case["orders"], strict=True
    ):
        assert up * down == 0.0
        assert up + down <= orders + 1.0 + 1e-12


@pytest.fixture(scope="module")
def coupling_figure() -> dict[str, Any]:
    """Return the coupling figure, with two congestion costs on a coarse grid."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(coupling, "_CONGESTION_GAME", CONGESTION)
        patch.setattr(coupling, "_CONGESTION_COSTS", (0.0, 2.0))
        return coupling.figure()


def test_coupling_figure_holds_one_equilibrium_per_weight(
    coupling_figure: dict[str, Any],
) -> None:
    data = coupling_figure

    assert [run["mean_weight"] for run in data["runs"]] == [-1.0, 0.0, 0.5, 1.0]
    assert data["times"][0] == 0.0
    assert data["times"][-1] == pytest.approx(4.0)
    for run in data["runs"]:
        assert len(run["mean"]) == len(run["deviation"]) == len(data["times"])
        assert run["mean"][0] == data["game"]["initial_mean"]
        assert run["deviation"][0] == pytest.approx(0.7)
        assert run["monotone"] == (run["mean_weight"] <= 0.0)


def test_coupling_figure_means_rise_with_the_weight_toward_their_limits(
    coupling_figure: dict[str, Any],
) -> None:
    runs = coupling_figure["runs"]

    middle = [run["mean"][40] for run in runs]
    assert middle == sorted(middle)
    stationary = [run["stationary_mean"] for run in runs]
    assert stationary == pytest.approx([0.4, 2.0 / 3.0, 1.0, 2.0], abs=1e-4)
    # The mean at t = 2 lies below its limit and above the start.
    assert all(
        0.0 < mean < limit for mean, limit in zip(middle, stationary, strict=True)
    )


def test_congestion_raises_the_stockout_probability(
    coupling_figure: dict[str, Any],
) -> None:
    data = coupling_figure["congestion"]
    free, congested = data["runs"]

    assert (data["lower"], data["upper"], data["size"]) == (-6.0, 8.0, CONGESTION.size)
    assert len(data["times"]) == CONGESTION.steps + 1
    assert [free["congestion_cost"], congested["congestion_cost"]] == [0.0, 2.0]
    for run in data["runs"]:
        assert run["converged"]
        assert len(run["density"]) == len(run["stockout"]) == len(data["times"])
        assert all(len(row) == data["size"] for row in run["density"])
    # The same initial density, then a flatter density with more mass below
    # zero at every later time.
    assert free["stockout"][0] == congested["stockout"][0]
    assert all(
        later > earlier
        for earlier, later in zip(
            free["stockout"][1:], congested["stockout"][1:], strict=True
        )
    )
    assert max(congested["density"][-1]) < max(free["density"][-1])


@pytest.fixture(scope="module")
def ergodic_figure() -> dict[str, Any]:
    """Return the long-horizon figure on two short horizons."""
    with pytest.MonkeyPatch.context() as patch:
        for name, value in SMALL_ERGODIC.items():
            patch.setattr(ergodic, name, value)
        return ergodic.figure()


def test_long_horizon_figure_holds_one_converged_solve_per_horizon(
    ergodic_figure: dict[str, Any],
) -> None:
    data = ergodic_figure
    spacing = (data["upper"] - data["lower"]) / (data["size"] - 1)

    assert (data["lower"], data["upper"], data["size"]) == (-6.0, 8.0, CONGESTION.size)
    assert data["congestion_cost"] == 1.0
    assert [run["horizon"] for run in data["runs"]] == [1.0, 2.0]
    for run in data["runs"]:
        steps = int(4 * run["horizon"])
        assert run["converged"]
        assert run["times"][0] == 0.0
        assert run["times"][-1] == pytest.approx(run["horizon"])
        assert len(run["times"]) == len(run["density"]) == len(run["distance"])
        assert len(run["times"]) == steps + 1
        for row in run["density"]:
            assert len(row) == data["size"]
            assert min(row) >= 0.0
            assert spacing * sum(row) == pytest.approx(1.0, abs=1e-3)


def test_long_horizon_costs_give_the_average_and_the_slope(
    ergodic_figure: dict[str, Any],
) -> None:
    short, long = ergodic_figure["runs"]

    for run in (short, long):
        assert run["cost_rate"] == pytest.approx(run["cost"] / run["horizon"], abs=1e-4)
    assert short["cost_slope"] is None
    assert long["cost_slope"] == pytest.approx(
        (long["cost"] - short["cost"]) / (long["horizon"] - short["horizon"]),
        abs=2e-4,
    )
    # Each unit of time costs the firm a positive amount.
    assert long["cost"] > short["cost"] > 0.0


def test_long_horizon_reference_is_the_stationary_solution_of_the_game(
    ergodic_figure: dict[str, Any],
) -> None:
    data = ergodic_figure
    reference = data["reference"]
    spacing = (data["upper"] - data["lower"]) / (data["size"] - 1)
    result = meanflux.ErgodicSolver(tol=data["tol"]).solve(SMALL_GAME.ergodic_problem())

    assert reference["converged"]
    assert reference["iterations"] == int(result.status.num_iterations)
    assert reference["ergodic_constant"] == pytest.approx(
        float(result.ergodic_constant), abs=1e-4
    )
    assert reference["density"] == pytest.approx(result.density[0].tolist(), abs=1e-4)
    assert spacing * sum(reference["density"]) == pytest.approx(1.0, abs=1e-3)
    # The density starts away from the stationary one and leaves it again
    # near the end of the horizon.
    for run in data["runs"]:
        assert min(run["distance"]) < run["distance"][0]
        assert min(run["distance"]) < run["distance"][-1]
        assert all(value >= 0.0 for value in run["distance"])


def test_ergodic_solves_converge_to_the_closed_form_at_first_order(
    ergodic_figure: dict[str, Any],
) -> None:
    data = ergodic_figure["convergence"]
    coarse, fine = data["rows"]

    assert (data["lower"], data["upper"], data["mean_weight"]) == (-6.0, 8.0, -1.0)
    # Mean c_h xbar / (c_h + kappa (1 - theta)) and variance nu c / P.
    assert data["mean"] == pytest.approx(0.4, abs=1e-4)
    assert data["deviation"] == pytest.approx(
        math.sqrt(0.18 / math.sqrt(3.0)), abs=1e-4
    )
    assert [row["size"] for row in data["rows"]] == [101, 201]
    for row in data["rows"]:
        assert row["converged"]
        # The start is not the solution, so the coupled stage iterates.
        assert row["iterations"] > 0
        assert row["mass_error"] < 1e-13
        # Positive by detailed balance, whatever the rounding.
        assert row["min_density"] > 0.0
        assert row["mean_error"] < 1e-3
    assert fine["mean_error"] < coarse["mean_error"] / 4
    assert list(data["orders"]) == [
        "value",
        "order_rate",
        "ergodic_constant",
        "variance",
        "density",
    ]
    for name, (order,) in data["orders"].items():
        assert 0.85 < order < 1.1
        assert order == pytest.approx(
            math.log2(coarse["errors"][name] / fine["errors"][name]), abs=0.01
        )


def test_newsvendor_figure_holds_the_stockouts_of_the_library(
    ergodic_figure: dict[str, Any],
) -> None:
    data = ergodic_figure["newsvendor"]
    pairs = SMALL_COST_PAIRS
    problem = newsvendor_problem(pairs, size=73)
    result = meanflux.ErgodicSolver(tol=1e-11).solve(problem)
    stockout = lower_partial_moment(result.density, 0.0, grid=problem.grid)

    assert (data["lower"], data["upper"], data["size"]) == (-8.0, 10.0, 73)
    assert data["converged"]
    assert data["nodes"] == [
        dict(zip(NEWSVENDOR_NODES, values, strict=True))
        for values in zip(*NEWSVENDOR_NODES.values(), strict=True)
    ]
    assert [
        (pair["holding_cost"], pair["backlog_cost"]) for pair in data["pairs"]
    ] == list(pairs)
    for index, pair in enumerate(data["pairs"]):
        assert pair["ratio"] == pytest.approx(
            newsvendor_stockout_probability(*pairs[index]), abs=1e-6
        )
        assert pair["stockout"] == pytest.approx(stockout[index].tolist(), abs=1e-6)
        assert len(pair["density"]) == len(NEWSVENDOR_NODES["demand"])
        for row, expected in zip(
            pair["density"], result.density[index].tolist(), strict=True
        ):
            assert row == pytest.approx(expected, abs=1e-4)
            assert 0.25 * sum(row) == pytest.approx(1.0, abs=1e-3)
            # The density stays away from both reflecting ends.
            assert max(row[0], row[-1]) < 1e-3
        # Within three points of the ratio on the coarse grid (measured 2.8e-2).
        assert max(abs(value - pair["ratio"]) for value in pair["stockout"]) < 0.03


def test_newsvendor_gap_falls_faster_than_first_order(
    ergodic_figure: dict[str, Any],
) -> None:
    refinement = ergodic_figure["newsvendor"]["refinement"]
    coarse, fine = refinement["rows"]

    assert [row["size"] for row in refinement["rows"]] == [73, 145]
    assert [row["spacing"] for row in refinement["rows"]] == [0.25, 0.125]
    assert list(coarse["errors"]) == [f"node {node}" for node in range(4)]
    assert coarse["converged"]
    assert fine["converged"]
    for name, (order,) in refinement["orders"].items():
        # Measured 1.30 to 3.03 between 73 and 145 points.
        assert order > 1.1
        assert order == pytest.approx(
            math.log2(coarse["errors"][name] / fine["errors"][name]), abs=0.01
        )


@pytest.fixture(scope="module")
def boundary_density_figure() -> dict[str, Any]:
    """Return the boundary density figure, whose games take a second."""
    return boundary_density.figure()


def test_boundary_density_figure_sets_a_truncated_grid_next_to_a_longer_one(
    boundary_density_figure: dict[str, Any],
) -> None:
    bound = boundary_density_figure["bound"]
    lower_end, upper_end = boundary_density_figure["games"]

    for game, end, other in (
        (lower_end, "lower", "upper"),
        (upper_end, "upper", "lower"),
    ):
        short, long = game["grids"]
        for grid in game["grids"]:
            # The truncation shows in neither the convergence nor the mass.
            assert grid["converged"]
            spacing = (grid["upper"] - grid["lower"]) / (grid["size"] - 1)
            assert spacing == pytest.approx(0.35, abs=1e-5)
            for row in grid["density"]:
                assert len(row) == grid["size"]
                assert spacing * sum(row) == pytest.approx(1.0, abs=1e-3)
            assert len(grid["density"]) == len(game["times"])
            assert len(grid["ratio"][end]) == len(game["times"])
            assert max(grid["ratio"][other]) < 1e-12
        assert (short["lower"], short["upper"]) == (-6.0, 8.0)
        assert abs(long[end]) > abs(short[end])
        assert long[other] == short[other]
        assert max(short["ratio"][end]) > bound > max(long["ratio"][end])
        assert (short["warned"], long["warned"]) == (True, False)
    # The first game becomes truncated during the horizon, and at its end
    # the density peaks at the end of the grid. The second is truncated at
    # every time point.
    ratio = lower_end["grids"][0]["ratio"]["lower"]
    assert ratio[0] < bound
    assert ratio == sorted(ratio)
    assert ratio[-1] == 1.0
    assert min(upper_end["grids"][0]["ratio"]["upper"]) > bound


def test_boundary_density_figure_holds_the_ratios_of_the_named_game(
    boundary_density_figure: dict[str, Any],
) -> None:
    game = boundary_density_figure["games"][1]
    problem = UPPER_END.problem()
    result = meanflux.NewtonSolver(tol=1e-9).solve(problem)
    ratios = result.relative_boundary_density()[0]

    short, long = game["grids"]
    assert game["times"][-1] == UPPER_END.horizon
    for index, end in enumerate(("lower", "upper")):
        assert short["ratio"][end] == pytest.approx(ratios[:, index].tolist(), rel=1e-2)
    # The distance compares the densities on the points of the longer grid.
    added = long["size"] - short["size"]
    for step, distance in enumerate(game["distance"]):
        padded = short["density"][step] + [0.0] * added
        gaps = [abs(a - b) for a, b in zip(padded, long["density"][step], strict=True)]
        assert distance == pytest.approx(problem.grid.spacing * sum(gaps), abs=1e-3)


@pytest.fixture(scope="module")
def continuation_figure() -> dict[str, Any]:
    """Return the continuation figure on nine targets and a coarse grid."""
    with pytest.MonkeyPatch.context() as patch:
        for name, value in SMALL_CONTINUATION.items():
            patch.setattr(continuation, name, value)
        return continuation.figure()


def test_continuation_figure_holds_the_two_passes_of_the_library(
    continuation_figure: dict[str, Any],
) -> None:
    data = continuation_figure
    targets = torch.linspace(-4.0, 4.0, 9, dtype=torch.float64)
    problem = saturating_target_problem(targets.unsqueeze(-1), size=81)
    solver = meanflux.ErgodicSolver(tol=data["tol"])

    assert (data["lower"], data["upper"], data["size"]) == (-8.0, 8.0, 81)
    assert data["game"] == SATURATING_TARGET_GAME
    assert data["targets"] == targets.tolist()
    assert [item["name"] for item in data["passes"]] == ["forward", "reverse"]
    for item in data["passes"]:
        result = meanflux.ContinuationSolver(solver, reverse=item["reverse"]).solve(
            problem
        )
        assert item["converged"]
        assert item["iterations"] == result.status.num_iterations.tolist()
        for row, expected in zip(
            item["density"], result.density[:, 0].tolist(), strict=True
        ):
            assert row == pytest.approx(expected, abs=1e-5)
            assert problem.grid.spacing * sum(row) == pytest.approx(1.0, abs=1e-3)
            # The density stays away from both reflecting ends.
            assert max(row[0], row[-1]) < 1e-6
    cold = solver.solve(problem)
    assert data["cold"]["converged"]
    assert data["cold"]["iterations"] == cold.status.num_iterations.tolist()


def test_continuation_passes_differ_between_the_folds_of_the_closed_form(
    continuation_figure: dict[str, Any],
) -> None:
    data = continuation_figure
    forward, backward = data["passes"]
    shape = {
        name: SATURATING_TARGET_GAME[name]
        for name in (
            "deviation_cost",
            "coupling_deviation_cost",
            "amplitude",
            "steepness",
        )
    }
    lower, upper = saturating_target_folds(**shape)

    assert data["folds"] == pytest.approx([lower, upper], abs=1e-5)
    for index, target in enumerate(data["targets"]):
        roots = [
            item.mean
            for item in saturating_target_equilibria(
                target=target, **SATURATING_TARGET_GAME
            )
        ]
        assert data["roots"][index] == pytest.approx(roots, abs=1e-5)
        assert len(roots) == (3 if lower < target < upper else 1)
        # The forward pass is on the lowest equilibrium and the reverse
        # pass on the highest, within the error of the coarse grid
        # (measured 3.4e-4).
        assert forward["mean"][index] == pytest.approx(roots[0], abs=1e-3)
        assert backward["mean"][index] == pytest.approx(roots[-1], abs=1e-3)
    between = [index for index, roots in enumerate(data["roots"]) if len(roots) == 3]
    assert len(between) == 5
    # Without a guess some targets are solved at the middle equilibrium,
    # which no pass returns.
    middle = [
        index
        for index in between
        if abs(data["cold"]["mean"][index] - data["roots"][index][1]) < 1e-3
    ]
    assert len(middle) >= 2
    # A point on the branch of the point before takes few iterations.
    assert max(forward["iterations"][1:7]) <= 6
    assert forward["iterations"][7] > 12


def test_continuation_curve_is_the_closed_form_of_every_equilibrium(
    continuation_figure: dict[str, Any],
) -> None:
    data = continuation_figure
    curve = data["curve"]
    shape = {
        name: SATURATING_TARGET_GAME[name]
        for name in (
            "deviation_cost",
            "coupling_deviation_cost",
            "amplitude",
            "steepness",
        )
    }

    assert len(curve["mean"]) == len(curve["target"]) == 41
    assert curve["mean"] == sorted(curve["mean"])
    # The curve runs from the equilibrium of the first target to that of
    # the last one.
    assert curve["mean"][0] == pytest.approx(data["roots"][0][0], abs=1e-5)
    assert curve["mean"][-1] == pytest.approx(data["roots"][-1][-1], abs=1e-5)
    assert curve["target"][0] == pytest.approx(data["targets"][0], abs=1e-4)
    assert curve["target"][-1] == pytest.approx(data["targets"][-1], abs=1e-4)
    for mean, target in zip(curve["mean"], curve["target"], strict=True):
        assert target == pytest.approx(
            saturating_target_at_mean(mean, **shape), abs=1e-4
        )


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_browser_helpers_order_a_pass_and_split_the_curve_of_equilibria() -> None:
    # A curve that rises, falls and rises again, as with three equilibria.
    curve = {"mean": [-2, -1, 0, 1, 2], "target": [-3, 1, 0, -1, 3]}
    iterations = [5, 2, 3, 90, 2]
    check = f"""
    const figures = require({json.dumps(str(SCRIPT))});
    const branches = figures.curveBranches({json.dumps(curve)});
    const iterations = {json.dumps(iterations)};
    const order = figures.passOrder(5, true);
    console.log(JSON.stringify([
      figures.passOrder(3, false),
      order,
      branches,
      figures.iterationRange(iterations, figures.passOrder(5, false), [0, 3]),
      figures.iterationRange(iterations, order, [0]),
    ]));
    """

    result = subprocess.run(
        ["node", "-e", check], capture_output=True, encoding="utf-8", check=True
    )

    forward, backward, branches, on_branch, after_first = json.loads(result.stdout)
    assert forward == [0, 1, 2]
    assert backward == [4, 3, 2, 1, 0]
    assert [branch["middle"] for branch in branches] == [False, True, False]
    # Each part starts at the point where the part before ends.
    assert branches[0]["points"] == [[-3, -2], [1, -1]]
    assert branches[1]["points"] == [[1, -1], [0, 0], [-1, 1]]
    assert branches[2]["points"] == [[-1, 1], [3, 2]]
    assert on_branch == [2, 3]
    assert after_first == [2, 90]


@pytest.fixture(scope="module")
def solver_figure() -> dict[str, Any]:
    """Return the solver figure with the plain iteration and Aitken's rule.

    The chunked solves run in one and in two chunks only, and the grid is
    refined once.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(solvers, "_RELAXATIONS", (1.0,))
        patch.setattr(solvers, "_CHUNK_SIZES", (64, 32))
        patch.setattr(solvers, "_REFINEMENTS", ((71, 10), (141, 20)))
        patch.setattr(solvers, "_RESIDUAL_COUNTS", ONE_ITERATION)
        return solvers.figure()


def test_solver_figure_holds_one_column_per_relaxation(
    solver_figure: dict[str, Any],
) -> None:
    weights = solver_figure["mean_weights"]
    column, aitken = solver_figure["columns"]

    assert weights == [-2.0, -1.0, 0.0, 0.5, 1.0]
    assert solver_figure["times"][-1] == pytest.approx(2.0)
    assert column["relaxation"] == 1.0
    assert column["acceleration"] is None
    assert aitken["acceleration"] == "aitken"
    for key in ("converged", "iterations", "residual", "mean"):
        assert len(column[key]) == len(weights)
    for mean, exact in zip(column["mean"], solver_figure["exact_mean"], strict=True):
        assert len(mean) == len(exact) == len(solver_figure["times"])
        assert mean[0] == pytest.approx(exact[0], abs=1e-3)


def test_plain_iteration_diverges_only_for_the_strongly_monotone_weight(
    solver_figure: dict[str, Any],
) -> None:
    column, _ = solver_figure["columns"]
    tol = solver_figure["tol"]

    assert column["converged"] == [False, True, True, True, True]
    assert column["residual"][0] > 1.0
    # A coupling cost that does not read the density needs one iteration.
    assert column["iterations"][2] == 1
    for converged, residual, mean, exact in zip(
        column["converged"],
        column["residual"],
        column["mean"],
        solver_figure["exact_mean"],
        strict=True,
    ):
        if converged:
            assert residual < tol
            # First order in a time step of 0.2.
            assert max(abs(a - b) for a, b in zip(mean, exact, strict=True)) < 0.2


def test_launch_parts_add_up_to_one_iteration_of_the_solver(
    solver_figure: dict[str, Any],
) -> None:
    data = solver_figure["launches"]
    counts = {part["key"]: part["operations"] for part in data["parts"]}

    assert (data["scenarios"], data["size"], data["steps"]) == (64, 201, 10)
    assert list(counts) == [
        "tridiagonal",
        "hamiltonian",
        "newton",
        "fokker_planck",
        "rest",
    ]
    assert all(count > 0 for count in counts.values())
    assert sum(counts.values()) == data["per_iteration"]
    # The tridiagonal solves of the Newton iterations are the largest part.
    assert max(counts, key=counts.__getitem__) == "tridiagonal"
    assert counts["tridiagonal"] % (data["steps"] * data["newton_iterations"]) == 0


def test_chunks_trade_memory_for_operations(solver_figure: dict[str, Any]) -> None:
    data = solver_figure["chunks"]
    whole, halves = data["rows"]
    outputs = 3 * data["scenarios"]

    assert (data["scenarios"], data["size"], data["steps"]) == (64, 201, 10)
    assert data["trajectory_bytes"] == 8 * (data["steps"] + 1) * data["size"]
    assert (whole["chunk_size"], whole["chunks"]) == (64, 1)
    assert (halves["chunk_size"], halves["chunks"]) == (32, 2)
    # The peak of a whole solve, within the budget of 12.5 trajectories.
    assert 10.0 * 64 < whole["peak"] <= 12.5 * 64
    # The outputs of every scenario and the peak of a solve of one chunk.
    assert outputs < halves["peak"] <= outputs + 13 * 32
    # Each chunk costs a solve of its size and three copies, and the
    # outputs and statuses six operations more. The tridiagonal solver picks
    # its reduction levels from the number of systems and of CPU threads, so
    # a solve of half the batch costs at most the operations of the whole
    # one, and how much less depends on the machine.
    assert whole["operations"] < halves["operations"] <= 2 * whole["operations"] + 12


def test_refined_solves_converge_to_the_closed_form_at_first_order(
    solver_figure: dict[str, Any],
) -> None:
    data = solver_figure["convergence"]
    coarse, fine = data["rows"]

    assert (data["horizon"], data["lower"], data["upper"]) == (1.0, -6.0, 8.0)
    assert data["bulk"] == [-2.5, 4.0]
    assert [(row["size"], row["steps"]) for row in data["rows"]] == [
        (71, 10),
        (141, 20),
    ]
    for row in data["rows"]:
        assert row["converged"]
        assert row["step_size"] == pytest.approx(row["spacing"] / 2)
        # Mass to rounding and a positive density, at every grid.
        assert row["mass_drift"] < 1e-13
        assert row["min_density"] > 0.0
    assert list(data["orders"]) == ["value", "order_rate", "mean", "variance"]
    for name, (order,) in data["orders"].items():
        assert 0.85 < order < 1.1
        assert order == pytest.approx(
            math.log2(coarse["errors"][name] / fine["errors"][name]), abs=0.01
        )


@pytest.fixture(scope="module")
def residual_figure() -> dict[str, Any]:
    """Return the residual figure at two budgets of Newton's method.

    The fixed point is followed at one budget, half the largest of the site.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            solvers,
            "_RESIDUAL_COUNTS",
            {"NewtonSolver": (4, 10), "FixedPointSolver": (16,)},
        )
        return solvers.residuals()


def test_residual_figure_holds_newton_and_the_three_modes_of_the_fixed_point(
    residual_figure: dict[str, Any],
) -> None:
    data = residual_figure
    costs = data["congestion_costs"]
    modes = [
        (series["solver"], series["relaxation"], series["acceleration"])
        for series in data["series"]
    ]

    assert (data["size"], data["steps"], data["horizon"]) == (41, 8, 1.0)
    assert costs == [2.0, 8.0, 32.0]
    assert modes == [
        ("NewtonSolver", 1.0, None),
        ("FixedPointSolver", 1.0, None),
        ("FixedPointSolver", 0.5, None),
        ("FixedPointSolver", 1.0, "aitken"),
    ]
    for series in data["series"]:
        assert len(series["residual"]) == len(series["iterations"])
        assert all(len(row) == len(costs) for row in series["residual"])
    newton, plain, _, aitken = data["series"]
    # An iteration of Newton's method is ten GMRES iterations of two sweeps
    # each. Their solves are substitutions with one factorisation, so it
    # costs less than two plain iterations, whose HJB steps solve again in
    # each of their Newton iterations. Aitken's rule adds a few operations to
    # a plain iteration.
    assert plain["operations"] < newton["operations"] < 2 * plain["operations"]
    assert plain["operations"] < aitken["operations"] < plain["operations"] + 50


def test_newton_reaches_the_level_where_the_fixed_point_does_not(
    residual_figure: dict[str, Any],
) -> None:
    # The claims of the caption on the solver page.
    level = residual_figure["level"]
    newton, plain, damped, aitken = residual_figure["series"]

    assert level == 1e-10
    assert newton["iterations"] == [4, 10]
    # Four iterations solve the weakest congestion, ten every one.
    assert [value < level for value in newton["residual"][0]] == [True, False, False]
    assert all(value < level for value in newton["residual"][1])
    # After 16 iterations the plain iteration has not converged from the
    # second cost on, and a relaxation of one half not at the third.
    (plain_row,), (damped_row,), (aitken_row,) = (
        plain["residual"],
        damped["residual"],
        aitken["residual"],
    )
    assert level < plain_row[0] < 0.1
    assert min(plain_row[1:]) > 1.0
    assert damped_row[1] < 1e-2 < 1.0 < damped_row[2]
    # Aitken's rule lowers the residual on every cost, slowly on the last.
    assert aitken_row[0] < level < aitken_row[1] < 1e-4 < aitken_row[2] < 0.1


def test_newton_residual_falls_quadratically_to_rounding() -> None:
    data = time_steps.figure()

    assert [run["step_size"] for run in data["runs"]] == [0.01, 0.1, 1.0]
    for run in data["runs"]:
        residual = run["residual"]
        assert residual[0] > 1.0
        # Quadratic convergence, until the rounding level of the residual.
        for before, after in itertools.pairwise(residual[1:]):
            assert after <= max(before**2, 1e-11)
        assert run["mass_drift"] < 1e-14
        assert len(run["iterates"]) == len(residual) == 9
        assert all(len(item) == len(data["points"]) for item in run["iterates"])
    small_steps = data["runs"][:2]
    assert all(
        run["residual"][data["default_iterations"]] < 1e-11 for run in small_steps
    )


def test_newton_residual_vanishes_at_the_solution_of_the_step() -> None:
    value_next = torch.zeros(1, 401, dtype=torch.float64)

    initial = time_steps.residual(value_next, value_next, 0.1)
    converged = time_steps.newton_run(0.1)

    assert initial > 1.0
    assert converged["residual"][-1] < 1e-11
    assert converged["iterates"][0][0] == pytest.approx(0.05 * 15.0**2)


def test_measure_returns_the_median_and_the_best_time() -> None:
    calls: list[int] = []

    result = benchmarks.measure(lambda: calls.append(1), device=CPU, samples=3)

    assert 0.0 < result["best"] <= result["median"]
    assert len(calls) >= 2 + 1 + 3


@pytest.mark.usefixtures("small_benchmarks")
def test_benchmark_summary_counts_operations_and_no_host_syncs() -> None:
    rows = {row["key"]: row for row in benchmarks.summary(CPU)}

    assert list(rows) == list(benchmarks.ROUTINES)
    assert all(row["label"] == benchmarks.ROUTINES[key] for key, row in rows.items())
    assert all(row["host_syncs"] == 0 for row in rows.values())
    assert all(0.0 < row["best"] <= row["median"] for row in rows.values())
    # The budgets of the test suite, read here by the same recorder.
    assert rows["upwind_generator"]["operations"] == 7
    assert rows["one_sided_differences"]["operations"] == 4
    assert rows["midpoint"]["operations"] == 2
    solve = rows["solve_tridiagonal"]["operations"]
    assert rows["implicit_step"]["operations"] > solve + 7
    assert rows["thomas"]["operations"] > solve


@pytest.mark.usefixtures("small_benchmarks")
@pytest.mark.parametrize(
    ("axis", "values", "fixed"), [("systems", [1, 3], 17), ("size", [9, 17], 4)]
)
def test_benchmark_scaling_times_every_routine_at_every_point(
    axis: str, values: list[int], fixed: int
) -> None:
    data = benchmarks.scaling(CPU, axis=axis)

    assert (data["axis"], data["values"], data["fixed"]) == (axis, values, fixed)
    assert [series["key"] for series in data["series"]] == list(benchmarks.ROUTINES)
    assert all(
        len(series["median"]) == 2 and min(series["median"]) > 0.0
        for series in data["series"]
    )


def test_benchmark_scaling_rejects_an_unknown_axis() -> None:
    with pytest.raises(ValueError, match="axis"):
        benchmarks.scaling(CPU, axis="time")


def test_allocator_is_measured_on_linux_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")

    assert benchmarks.allocator() is None
    with pytest.raises(OSError, match="Windows"):
        benchmarks.allocation_sample("solve_tridiagonal", (4, 17), 2)


def test_allocation_sample_rejects_an_unknown_routine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")

    with pytest.raises(ValueError, match="ALLOCATOR_ROUTINES"):
        benchmarks.allocation_sample("thomas", (4, 17), 2)


@pytest.mark.usefixtures("small_benchmarks")
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="glibc only")
def test_allocator_compares_the_default_with_fixed_thresholds() -> None:
    result = benchmarks.allocator()

    assert result is not None
    assert result["thresholds"] == benchmarks.THRESHOLDS
    assert [
        (row["routine"], row["shape"], row["setting"], row["solves"])
        for row in result["rows"]
    ] == [
        ("solve_tridiagonal", [4, 17], "default", 2),
        ("solve_tridiagonal", [4, 17], "fixed", 2),
        ("fixed_point", [3, 17, 2], "default", 1),
        ("fixed_point", [3, 17, 2], "fixed", 1),
    ]
    assert {row["label"] for row in result["rows"]} == set(
        benchmarks.ALLOCATOR_ROUTINES.values()
    )
    assert all(
        row["faults"] >= 0.0 and row["milliseconds"] > 0.0 for row in result["rows"]
    )


@pytest.mark.skipif(sys.platform == "win32", reason="no resource module")
@pytest.mark.parametrize(
    ("routine", "shape"), [("solve_tridiagonal", (4, 17)), ("fixed_point", (3, 17, 2))]
)
def test_allocation_sample_counts_the_page_faults_of_each_solve(
    routine: str, shape: tuple[int, ...]
) -> None:
    sample = benchmarks.allocation_sample(routine, shape, 3)

    assert sample["faults"] >= 0.0
    assert sample["milliseconds"] > 0.0


def test_benchmark_environment_names_the_device_and_the_versions() -> None:
    environment = benchmarks.environment(CPU)

    assert (environment["device"], environment["device_name"]) == ("cpu", "CPU")
    assert environment["torch"] == torch.__version__
    assert environment["meanflux"] == meanflux.__version__
    assert environment["threads"] == torch.get_num_threads()
    assert environment["processor"]
    assert environment["dtype"] == "float64"


def test_benchmark_commit_is_none_without_git(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(*args: object, **kwargs: object) -> None:
        raise OSError("git is not installed")

    monkeypatch.setattr(subprocess, "run", missing)

    assert benchmarks.environment(CPU)["commit"] is None


@pytest.mark.usefixtures("small_benchmarks")
def test_benchmark_device_comes_from_the_environment_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(benchmarks.DEVICE_VARIABLE, "cpu")
    monkeypatch.setattr(sys, "platform", "win32")

    data = benchmarks.figure()

    assert data["environment"]["device"] == "cpu"
    assert data["workload"] == {"systems": 4, "size": 17, "step": 0.01}
    assert data["allocator"] is None
    assert [row["key"] for row in data["summary"]] == list(benchmarks.ROUTINES)
    assert data["network"]["nodes"] == [2, 3, 5]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_browser_helpers_format_the_benchmark_axes() -> None:
    check = f"""
    const figures = require({json.dumps(str(SCRIPT))});
    const scale = figures.logScale(1, 100, 0, 200);
    console.log(JSON.stringify([
      figures.logTicks(2e-5, 3e-1),
      figures.logTicks(1e-4, 5e-3),
      [1.234, 0.0412, 3.3e-4, 2.2e-6, 5e-10].map(figures.formatSeconds),
      [1, 10, 100].map(scale),
      [7.8e-13, 0.57, 12.3].map(figures.formatResidual),
    ]));
    """

    result = subprocess.run(
        ["node", "-e", check], capture_output=True, encoding="utf-8", check=True
    )

    decades, dense, durations, positions, residuals = json.loads(result.stdout)
    assert decades == pytest.approx([1e-4, 1e-3, 1e-2, 1e-1])
    assert dense == pytest.approx([1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3])
    assert durations == ["1.23 s", "41.2 ms", "330 µs", "2.2 µs", "0.5 ns"]
    assert positions == pytest.approx([0.0, 100.0, 200.0])
    assert residuals == ["7.8e-13", "5.7e-1", "1.2e+1"]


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
        ["node", "-e", check], capture_output=True, encoding="utf-8", check=True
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


def test_aitken_rule_converges_for_every_weight_of_the_solver_figure(
    solver_figure: dict[str, Any],
) -> None:
    plain, aitken = solver_figure["columns"]

    # The weight that the plain iteration does not solve included, and in
    # fewer iterations over the five weights.
    assert aitken["converged"] == [True] * 5
    assert not plain["converged"][0]
    assert sum(aitken["iterations"]) < sum(plain["iterations"])
    for mean, exact in zip(aitken["mean"], solver_figure["exact_mean"], strict=True):
        # First order in a time step of 0.2.
        assert max(abs(a - b) for a, b in zip(mean, exact, strict=True)) < 0.2


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_browser_helper_names_a_column_by_its_relaxation_or_its_rule() -> None:
    columns = [
        {"relaxation": 0.75, "acceleration": None},
        {"relaxation": 1.0, "acceleration": "aitken"},
    ]
    check = f"""
    const figures = require({json.dumps(str(SCRIPT))});
    const columns = {json.dumps(columns)};
    const names = [figures.relaxationLabel, figures.relaxationPhrase];
    console.log(JSON.stringify(names.map((name) => columns.map(name))));
    """

    result = subprocess.run(
        ["node", "-e", check], capture_output=True, encoding="utf-8", check=True
    )

    assert json.loads(result.stdout) == [
        ["0.75", "Aitken"],
        ["ω = 0.75", "ω by Aitken's rule"],
    ]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_browser_helper_picks_the_fastest_converged_relaxation() -> None:
    columns = [
        {"converged": [False, True, True], "iterations": [60, 38, 1]},
        {"converged": [False, True, True], "iterations": [60, 18, 17]},
        {"converged": [False, False, True], "iterations": [60, 60, 1]},
    ]
    check = f"""
    const figures = require({json.dumps(str(SCRIPT))});
    const columns = {json.dumps(columns)};
    const rows = [0, 1, 2].map((row) => figures.fastestColumn(columns, row));
    console.log(JSON.stringify(rows));
    """

    result = subprocess.run(
        ["node", "-e", check], capture_output=True, encoding="utf-8", check=True
    )

    # No relaxation converged, the second is fastest, and a tie keeps the first.
    assert json.loads(result.stdout) == [-1, 1, 0]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_browser_helper_gives_the_share_of_each_part_in_percent() -> None:
    parts = [{"operations": 1}, {"operations": 2}, {"operations": 5}]
    check = f"""
    const figures = require({json.dumps(str(SCRIPT))});
    console.log(JSON.stringify(figures.shares({json.dumps(parts)})));
    """

    result = subprocess.run(
        ["node", "-e", check], capture_output=True, encoding="utf-8", check=True
    )

    assert json.loads(result.stdout) == [12.5, 25, 62.5]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_browser_script_is_valid_javascript() -> None:
    subprocess.run(["node", "--check", str(SCRIPT)], check=True)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_browser_helper_compares_a_chunk_size_with_one_chunk() -> None:
    rows = [
        {"peak": 700.0, "operations": 12000},
        {"peak": 350.0, "operations": 23000},
        {"peak": 280.0, "operations": 94000},
    ]
    check = f"""
    const figures = require({json.dumps(str(SCRIPT))});
    const rows = {json.dumps(rows)};
    console.log(JSON.stringify([0, 1, 2].map((i) => figures.chunkTradeOff(rows, i))));
    """

    result = subprocess.run(
        ["node", "-e", check], capture_output=True, encoding="utf-8", check=True
    )

    assert json.loads(result.stdout) == [
        {"memory": 100, "operations": 1},
        {"memory": 50, "operations": 1.9},
        {"memory": 40, "operations": 7.8},
    ]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_browser_helper_compares_stockout_with_the_first_run() -> None:
    runs = [{"stockout": [0.026, 0.24]}, {"stockout": [0.026, 0.3077]}]
    check = f"""
    const figures = require({json.dumps(str(SCRIPT))});
    const runs = {json.dumps(runs)};
    const pairs = [[0, 1], [1, 0], [1, 1]];
    const change = ([index, frame]) => figures.stockoutChange(runs, index, frame);
    console.log(JSON.stringify(pairs.map(change)));
    """

    result = subprocess.run(
        ["node", "-e", check], capture_output=True, encoding="utf-8", check=True
    )

    assert json.loads(result.stdout) == [0, 0, 6.8]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_browser_helper_measures_the_longest_window_below_a_level() -> None:
    times = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    cases = [
        [0.5, 0.005, 0.001, 0.02, 0.001, 0.002, 0.003],
        [0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02],
        [0.5, 0.01, 0.4, 0.4, 0.4, 0.4, 0.4],
        [0.001] * 7,
    ]
    check = f"""
    const figures = require({json.dumps(str(SCRIPT))});
    const times = {json.dumps(times)};
    const cases = {json.dumps(cases)};
    console.log(JSON.stringify(cases.map((d) => figures.settledSpan(times, d, 0.01))));
    """

    result = subprocess.run(
        ["node", "-e", check], capture_output=True, encoding="utf-8", check=True
    )

    # The last window is longer than the first, a lone point has no length,
    # and the level itself counts as settled.
    assert json.loads(result.stdout) == [1.0, 0, 0, 3.0]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_browser_helper_bounds_the_band_that_holds_the_density() -> None:
    points = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0]
    rows = [
        [0.0, 0.0, 0.001, 1.0, 0.2, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.5, 0.6, 0.3, 0.02, 0.0],
    ]
    check = f"""
    const figures = require({json.dumps(str(SCRIPT))});
    const [points, rows] = [{json.dumps(points)}, {json.dumps(rows)}];
    const band = (share) => figures.densityBand(points, rows, share);
    console.log(JSON.stringify([band(0.01), band(0.1), band(0.0005)]));
    """

    result = subprocess.run(
        ["node", "-e", check], capture_output=True, encoding="utf-8", check=True
    )

    assert json.loads(result.stdout) == [[0, 4], [0, 2], [-2, 4]]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_browser_helper_reads_the_orders_of_the_finest_grids() -> None:
    orders = {"value": [0.98, 0.99], "mean": [0.92, 0.96], "variance": [0.9, 1.01]}
    check = f"""
    const figures = require({json.dumps(str(SCRIPT))});
    console.log(JSON.stringify(figures.finestOrders({json.dumps(orders)})));
    """

    result = subprocess.run(
        ["node", "-e", check], capture_output=True, encoding="utf-8", check=True
    )

    assert json.loads(result.stdout) == [0.96, 1.01]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_browser_helpers_measure_the_gap_to_the_ratio_and_name_a_node() -> None:
    pair = {"ratio": 0.25, "stockout": [0.2504, 0.2489, 0.25]}
    node = dict(zip(NEWSVENDOR_NODES, (0.5, 0.6, 0.6, 0.8), strict=True))
    check = f"""
    const figures = require({json.dumps(str(SCRIPT))});
    const gap = figures.newsvendorGap({json.dumps(pair)});
    console.log(JSON.stringify([gap, figures.nodeLabel({json.dumps(node)})]));
    """

    result = subprocess.run(
        ["node", "-e", check], capture_output=True, encoding="utf-8", check=True
    )

    gap, label = json.loads(result.stdout)
    assert gap == pytest.approx(0.0011)
    assert label == "c 0.5, D 0.6, \u03c3 0.6, \u03c6 0.8"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_browser_helper_gives_round_linear_ticks_from_zero() -> None:
    check = f"""
    const figures = require({json.dumps(str(SCRIPT))});
    const highs = [715.8, 93902, 1, 0.3, 8];
    console.log(JSON.stringify(highs.map((high) => figures.linearTicks(high))));
    """

    result = subprocess.run(
        ["node", "-e", check], capture_output=True, encoding="utf-8", check=True
    )

    # Steps of 1, 2 or 5 times a power of ten, and the last tick covers the
    # largest value.
    assert json.loads(result.stdout) == [
        [0, 200, 400, 600, 800],
        [0, 50000, 100000],
        [0, 0.5, 1],
        [0, 0.1, 0.2, 0.3],
        [0, 2, 4, 6, 8],
    ]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_browser_helpers_find_the_truncated_end_and_when_it_is_reached() -> None:
    check = f"""
    const figures = require({json.dumps(str(SCRIPT))});
    const times = [0, 0.5, 1];
    console.log(JSON.stringify([
      figures.firstAbove(times, [1e-9, 2e-3, 1], 1e-3),
      figures.firstAbove(times, [1e-2, 1e-9, 1e-9], 1e-3),
      figures.firstAbove(times, [0, 1e-9, 1e-3], 1e-3),
      figures.truncatedEnd({{ lower: [0, 1], upper: [1e-3, 1e-15] }}),
      figures.truncatedEnd({{ lower: [0, 1e-34], upper: [7e-3, 4e-3] }}),
    ]));
    """

    result = subprocess.run(
        ["node", "-e", check], capture_output=True, encoding="utf-8", check=True
    )

    # The bound itself is not above the bound.
    assert json.loads(result.stdout) == [0.5, 0, None, "lower", "upper"]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_browser_helper_finds_the_first_budget_below_a_level() -> None:
    check = f"""
    const figures = require({json.dumps(str(SCRIPT))});
    const iterations = [1, 2, 4, 8];
    console.log(JSON.stringify([
      figures.firstBelow(iterations, [1, 1e-3, 1e-11, 1e-14], 1e-10),
      figures.firstBelow(iterations, [1e-12, 1, 1, 1], 1e-10),
      figures.firstBelow(iterations, [1, 1, 1, 1e-10], 1e-10),
      figures.firstBelow([], [], 1e-10),
    ]));
    """

    result = subprocess.run(
        ["node", "-e", check], capture_output=True, encoding="utf-8", check=True
    )

    # The level itself is not below the level.
    assert json.loads(result.stdout) == [4, 1, None, None]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_browser_helper_names_a_solver_with_its_relaxation() -> None:
    series = [
        {"solver": "NewtonSolver", "relaxation": 1.0, "acceleration": None},
        {"solver": "FixedPointSolver", "relaxation": 0.5, "acceleration": None},
        {"solver": "FixedPointSolver", "relaxation": 1.0, "acceleration": "aitken"},
    ]
    check = f"""
    const figures = require({json.dumps(str(SCRIPT))});
    console.log(JSON.stringify({json.dumps(series)}.map(figures.solverLabel)));
    """

    result = subprocess.run(
        ["node", "-e", check], capture_output=True, encoding="utf-8", check=True
    )

    assert json.loads(result.stdout) == [
        "Newton",
        "fixed point, ω = 0.5",
        "fixed point, ω by Aitken's rule",
    ]


@pytest.fixture(scope="module")
def gauss_seidel_figure() -> dict[str, Any]:
    """Return the figure of the Gauss-Seidel sweeps on a coarse grid."""
    with pytest.MonkeyPatch.context() as patch:
        for name, value in SMALL_GAUSS_SEIDEL.items():
            patch.setattr(gauss_seidel, name, value)
        return gauss_seidel.figure()


def test_sweep_figure_holds_the_runs_with_and_without_rationing(
    gauss_seidel_figure: dict[str, Any],
) -> None:
    data = gauss_seidel_figure
    rationed, plain = data["runs"]

    assert (data["lower"], data["upper"], data["size"]) == (-8.0, 10.0, 73)
    assert data["network"]["supplier"] == [None, 0, 0, 1, 1, 2]
    assert data["network"]["level"] == [0, 1, 1, 2, 2, 2]
    assert [node["role"] for node in data["nodes"]] == [
        "factory",
        "wholesaler",
        "wholesaler",
        "retailer",
        "retailer",
        "retailer",
    ]
    assert [(run["name"], run["rationing"]) for run in data["runs"]] == [
        ("with rationing", True),
        ("without rationing", False),
    ]
    assert all(run["converged"] for run in data["runs"])
    # The grid holds every stationary density.
    assert all(run["boundary_density"] < 1e-3 for run in data["runs"])
    residuals = [sweep["residual"] for sweep in rationed["sweeps"]]
    assert len(residuals) > 2
    # The first sweep moves the fill factors from one to about two thirds.
    assert residuals[0] > 0.1
    assert residuals == sorted(residuals, reverse=True)
    assert residuals[-1] <= data["tol"] < residuals[-2]
    # Without rationing the system is triangular, and the first sweep of
    # the run with rationing is that solve.
    (only,) = plain["sweeps"]
    assert only["residual"] == 0.0
    assert only["fill_factor"] == [1.0] * 6
    first = rationed["sweeps"][0]
    assert all(only[name] == first[name] for name in ("demand", "stockout", "mean"))


def test_sweep_figure_ends_at_the_solve_of_the_library(
    gauss_seidel_figure: dict[str, Any],
) -> None:
    data = gauss_seidel_figure
    run = data["runs"][0]
    last = run["sweeps"][-1]
    with pytest.MonkeyPatch.context() as patch:
        for name, value in SMALL_GAUSS_SEIDEL.items():
            patch.setattr(gauss_seidel, name, value)
        problem = gauss_seidel._problem(rationing=True)
    assert problem.network is not None
    solver: GaussSeidelSolver[Any, Any] = GaussSeidelSolver(
        ErgodicSolver(tol=data["tol"]), tol=data["tol"]
    )

    result = solver.solve(problem)

    grid = problem.grid
    assert int(result.status.num_iterations) == len(run["sweeps"])
    assert float(result.status.residual) == last["residual"]
    orders = order_flow(
        result.order_rate, result.density, network=problem.network, grid=grid
    )
    filled = fill_factor(result.density, network=problem.network, grid=grid)
    stockout = lower_partial_moment(result.density, 0.0, grid=grid).squeeze(-1)
    assert last["demand"] == pytest.approx((problem.demand + orders).tolist(), abs=1e-5)
    assert last["fill_factor"] == pytest.approx(filled.tolist(), abs=1e-5)
    assert last["stockout"] == pytest.approx(stockout.tolist(), abs=1e-5)


def test_sweep_figure_shows_the_couplings_of_the_network(
    gauss_seidel_figure: dict[str, Any],
) -> None:
    data = gauss_seidel_figure
    supplier = data["network"]["supplier"]
    nodes = data["nodes"]
    sweeps = data["runs"][0]["sweeps"]
    first, last = sweeps[0], sweeps[-1]

    for sweep in sweeps:
        for node, description in enumerate(nodes):
            # A leaf faces its own demand only, in every sweep.
            if node not in supplier:
                assert sweep["demand"][node] == description["demand"]
            # Without a coupling cost the stockout is the newsvendor ratio
            # at every demand, up to the error of the coarse grid.
            assert sweep["stockout"][node] == pytest.approx(
                description["ratio"], abs=5e-3
            )
    # At the fixed point the fill factor of a node is one minus the
    # stockout probability of its supplier, and one at the root.
    for node, above in enumerate(supplier):
        expected = 1.0 if above is None else 1.0 - last["stockout"][above]
        assert last["fill_factor"][node] == pytest.approx(expected, abs=2e-5)
    # A rationed customer orders more, so the demand grows upstream.
    for node in (0, 1, 2):
        assert last["demand"][node] > 1.2 * first["demand"][node]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_browser_helper_follows_a_sweep_level_by_level(
    gauss_seidel_figure: dict[str, Any], tmp_path: Path
) -> None:
    data = tmp_path / "gauss_seidel.json"
    data.write_text(json.dumps(gauss_seidel_figure))
    check = f"""
    const figures = require({json.dumps(str(SCRIPT))});
    const data = require({json.dumps(str(data))});
    const run = data.runs[0];
    const at = (sweep, solved) =>
      figures.sweepProgress(run, data.nodes, data.network.level, sweep, solved);
    console.log(JSON.stringify([at(0, 0), at(0, 1), at(0, 2), at(0, 3), at(1, 1)]));
    """

    result = subprocess.run(
        ["node", "-e", check], capture_output=True, encoding="utf-8", check=True
    )

    start, leaves, middle, whole, second = json.loads(result.stdout)
    nodes = gauss_seidel_figure["nodes"]
    first, later = gauss_seidel_figure["runs"][0]["sweeps"][:2]
    # Before the first sweep every node shows the data of the problem.
    assert [state["demand"] for state in start] == [node["demand"] for node in nodes]
    assert all(state["fill_factor"] == 1.0 for state in start)
    assert all(state["stockout"] is None and not state["solved"] for state in start)
    # The retailers are solved first, and nothing else has changed yet.
    assert [state["solved"] for state in leaves] == [False] * 3 + [True] * 3
    assert [state["stockout"] for state in leaves] == [None] * 3 + first["stockout"][3:]
    assert all(state["fill_factor"] == 1.0 for state in leaves)
    # The stockouts of the wholesalers then ration the retailers.
    assert [state["solved"] for state in middle] == [False] + [True] * 5
    assert [state["demand"] for state in middle][1:] == first["demand"][1:]
    assert [state["fill_factor"] for state in middle] == [
        1.0,
        1.0,
        1.0,
        *first["fill_factor"][3:],
    ]
    # After the root the state is the record of the sweep.
    for name in ("demand", "fill_factor", "stockout", "mean"):
        assert [state[name] for state in whole] == first[name]
    # A later sweep starts from the sweep before it.
    assert [state["demand"] for state in second] == [
        *first["demand"][:3],
        *later["demand"][3:],
    ]
    assert [state["fill_factor"] for state in second] == first["fill_factor"]


@pytest.mark.usefixtures("small_benchmarks")
def test_network_scaling_counts_the_operations_of_a_sweep_by_level() -> None:
    data = benchmarks.network_scaling(CPU)
    serial, distribution = data["series"]

    assert data["nodes"] == [2, 3, 5]
    assert data["game"] == {"scenarios": 2, "size": 17, "steps": 2}
    assert [series["key"] for series in data["series"]] == list(benchmarks.NETWORKS)
    assert serial["levels"] == [2, 3, 5]
    assert distribution["levels"] == [2, 2, 2]
    assert all(min(series["median"]) > 0.0 for series in data["series"])
    # Two nodes are the same network in both shapes.
    assert serial["operations"][0] == distribution["operations"][0]
    # A level costs one call of the node solver, whatever its width.
    assert serial["operations"] == sorted(set(serial["operations"]))
    assert max(distribution["operations"]) < serial["operations"][1]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_browser_helper_divides_the_operations_of_a_sweep_by_its_levels() -> None:
    series = {"operations": [120, 180, 300], "levels": [2, 3, 5]}
    check = f"""
    const figures = require({json.dumps(str(SCRIPT))});
    console.log(JSON.stringify(figures.operationsPerLevel({json.dumps(series)})));
    """

    result = subprocess.run(
        ["node", "-e", check], capture_output=True, encoding="utf-8", check=True
    )

    assert json.loads(result.stdout) == [60, 60, 60]
