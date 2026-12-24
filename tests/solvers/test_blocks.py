"""Tests for `meanflux.solvers._blocks`.

The loop runs here on a linear iteration whose residual halves at every
step, so the iteration at which each element converges is known in advance.
The solvers test it on their own iterations.
"""

import gc
import weakref
from functools import partial

import pytest
import torch

from meanflux.core.convergence import ConvergenceStatus
from meanflux.solvers._blocks import iterate_in_blocks
from tests.fixture_types import HostSyncCounter
from tools.cuda_graphs import GraphSpy

TOLERANCE = 1.0
# Halved until it is below one: 1, 4 and 6 iterations.
STARTS = (1.5, 12.0, 40.0)
COUNTS = (1, 4, 6)


def halve(iterate: torch.Tensor, status: ConvergenceStatus) -> tuple[torch.Tensor]:
    """Halve every element that has not converged."""
    return (status.freeze(iterate, 0.5 * iterate),)


def size(iterate: torch.Tensor) -> torch.Tensor:
    """Return the absolute value of the iterate, which is its residual."""
    return iterate.abs()


def begin(
    values: tuple[float, ...] = STARTS, device: str = "cpu"
) -> tuple[tuple[torch.Tensor, ...], ConvergenceStatus]:
    """Return the first state and its status."""
    iterate = torch.tensor(values, dtype=torch.float64, device=device)
    return (iterate,), ConvergenceStatus.start(size(iterate), tol=TOLERANCE)


def looped(max_iter: int) -> tuple[torch.Tensor, ConvergenceStatus]:
    """Iterate one step at a time without a checkpoint."""
    (iterate,), status = begin()
    for _ in range(max_iter):
        (iterate,) = halve(iterate, status)
        status = status.update(size(iterate), tol=TOLERANCE)
    return iterate, status


@pytest.mark.parametrize("check_interval", [1, 2, 4, 5, 100])
@pytest.mark.parametrize("max_iter", [1, 4, 6, 7, 20])
def test_blocks_equal_a_loop_over_the_iterations(
    max_iter: int, check_interval: int
) -> None:
    (iterate,), status, count, stopped = iterate_in_blocks(
        halve,
        size,
        begin,
        max_iter=max_iter,
        tol=TOLERANCE,
        check_interval=check_interval,
        cuda_graph=False,
    )

    expected, expected_status = looped(max_iter)
    assert torch.equal(iterate, expected)
    for name in ("converged", "num_iterations", "residual"):
        assert torch.equal(getattr(status, name), getattr(expected_status, name))
    assert status.num_iterations.tolist() == [min(n, max_iter) for n in COUNTS]
    # The loop ends at the first checkpoint after the last convergence, and
    # without one it uses its budget.
    checkpoint = -(-max(COUNTS) // check_interval) * check_interval
    assert stopped == (checkpoint <= max_iter)
    assert count == (checkpoint if stopped else max_iter)


def test_the_loop_ends_when_every_element_has_finished() -> None:
    def finished(iterate: torch.Tensor, status: ConvergenceStatus) -> torch.Tensor:
        return status.converged | (iterate < 6.0)

    (iterate,), status, count, stopped = iterate_in_blocks(
        halve,
        size,
        begin,
        max_iter=20,
        tol=TOLERANCE,
        check_interval=1,
        cuda_graph=False,
        finished=finished,
    )

    # The largest element is below 6 after three iterations, and an element
    # that has finished without converging keeps iterating until then.
    assert (count, stopped) == (3, True)
    assert iterate.tolist() == [0.75, 1.5, 5.0]
    assert status.converged.tolist() == [True, False, False]


def test_the_loop_reads_the_host_once_per_checkpoint(
    host_sync_counter: HostSyncCounter,
) -> None:
    with host_sync_counter() as syncs:
        iterate_in_blocks(
            halve,
            size,
            begin,
            max_iter=7,
            tol=1e-300,
            check_interval=3,
            cuda_graph=False,
        )

    assert syncs == ["__bool__"] * 2


def test_the_first_state_is_released_after_the_first_iteration() -> None:
    alive: list[bool] = []
    first: list[weakref.ref[torch.Tensor]] = []

    def start() -> tuple[tuple[torch.Tensor, ...], ConvergenceStatus]:
        state, status = begin()
        first.append(weakref.ref(state[0]))
        return state, status

    def step(iterate: torch.Tensor, status: ConvergenceStatus) -> tuple[torch.Tensor]:
        gc.collect()
        alive.append(first[0]() is not None)
        return halve(iterate, status)

    iterate_in_blocks(
        step,
        size,
        start,
        max_iter=3,
        tol=1e-300,
        check_interval=5,
        cuda_graph=False,
    )

    assert alive == [True, False, False]


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("max_iter", "replays"),
    # Blocks of two: eager, captured and replayed, replayed, and eager for
    # the remainder.
    [(2, 0), (3, 0), (4, 1), (6, 2), (7, 2)],
)
def test_full_blocks_after_the_first_are_replays_of_one_graph(
    monkeypatch: pytest.MonkeyPatch, max_iter: int, replays: int
) -> None:
    spy = GraphSpy(monkeypatch)
    start = partial(begin, (1.5, 12.0, 400.0), "cuda")
    results = [
        iterate_in_blocks(
            halve,
            size,
            start,
            max_iter=max_iter,
            tol=TOLERANCE,
            check_interval=2,
            cuda_graph=cuda_graph,
        )
        for cuda_graph in (False, True)
    ]

    assert (spy.captures, spy.replays) == (int(replays > 0), replays)
    (eager, *_), (graph, *_) = results
    assert torch.equal(eager[0], graph[0])
    for name in ("converged", "num_iterations", "residual"):
        assert torch.equal(getattr(results[0][1], name), getattr(results[1][1], name))
    assert results[0][2:] == results[1][2:]
