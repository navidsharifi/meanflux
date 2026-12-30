"""Solver graph construction on PyTorch versions with and without RNG slots."""

import pytest
import torch

from meanflux.core._cuda_graphs import _solver_graph


def test_solver_graph_requests_no_random_state(monkeypatch: pytest.MonkeyPatch) -> None:
    class Graph:
        def __init__(self, *, num_rng_states: int = 8) -> None:
            self.slots = num_rng_states

    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    graph = _solver_graph()
    assert isinstance(graph, Graph)
    assert graph.slots == 0


def test_solver_graph_supports_the_legacy_constructor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Graph:
        def __init__(self, keep_graph: bool = False) -> None:
            self.keep_graph = keep_graph

    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    graph = _solver_graph()
    assert isinstance(graph, Graph)
    assert not graph.keep_graph
