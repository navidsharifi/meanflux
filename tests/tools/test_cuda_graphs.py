"""Tests for `tools.cuda_graphs`."""

import pytest
import torch

from meanflux.numerics import solve_tridiagonal
from tests.oracles import tridiagonal_system
from tools.cuda_graphs import GraphSpy, as_if_captured, capture


def test_eager_work_sees_a_capture_inside_as_if_captured() -> None:
    with as_if_captured():
        assert torch.cuda.is_current_stream_capturing()


@pytest.mark.gpu
def test_a_replay_repeats_the_captured_work_on_new_inputs() -> None:
    system = tridiagonal_system(4, size=33, device="cuda")
    graph, solution = capture(lambda: solve_tridiagonal(*system))
    fresh = tridiagonal_system(4, size=33, device="cuda", seed=3)

    for tensor, values in zip(system, fresh, strict=True):
        tensor.copy_(values)
    graph.replay()
    torch.cuda.synchronize()

    with as_if_captured():
        assert torch.equal(solution, solve_tridiagonal(*fresh))


@pytest.mark.gpu
def test_spy_counts_captures_replays_and_synchronisations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    system = tridiagonal_system(4, size=33, device="cuda")
    spy = GraphSpy(monkeypatch)

    graph, _ = capture(lambda: solve_tridiagonal(*system))
    graph.replay()
    graph.replay()
    torch.cuda.synchronize()

    # `torch.cuda.graph` synchronises the device once when a capture begins.
    assert (spy.captures, spy.replays, spy.synchronizations) == (1, 2, 2)
