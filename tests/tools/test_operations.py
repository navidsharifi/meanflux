"""Tests for `tools.operations`.

`MemoryRecorder` is tested here. The other recorders are pinned by their
doctests and by the budgets of the test suite that use them, and here only
where a PyTorch release needs a workaround.
"""

from dataclasses import replace

import pytest
import torch

from meanflux import FixedPointSolver
from tests.instances import MEAN_TARGET, MEAN_TARGET_GAME, batched_problem
from tools.operations import MemoryRecorder, OperationRecorder

FLOAT = torch.ones((), dtype=torch.float64).element_size()


def test_an_allocation_counts_its_bytes_until_it_is_freed() -> None:
    x = torch.ones(100, dtype=torch.float64)

    with MemoryRecorder() as memory:
        y = x + 1.0
        during = memory.memory_allocated
        del y

    assert during == 100 * FLOAT
    assert memory.max_memory_allocated == 100 * FLOAT
    assert memory.memory_allocated == 0


def test_views_and_in_place_writes_allocate_nothing() -> None:
    x = torch.ones(100, dtype=torch.float64)

    with MemoryRecorder() as memory:
        x[10:].mul_(2.0)
        x.view(10, 10).t().add_(1.0)

    assert memory.max_memory_allocated == 0


def test_the_peak_is_the_largest_total_alive_at_once() -> None:
    x = torch.ones(100, dtype=torch.float64)

    with MemoryRecorder() as memory:
        for _ in range(3):
            y = x * 2.0
            del y
        z = torch.cat([x, x])
        w = z + 1.0

    assert memory.max_memory_allocated == 400 * FLOAT
    assert memory.memory_allocated == 400 * FLOAT
    del z, w
    assert memory.memory_allocated == 0


def test_a_view_keeps_its_storage_alive_after_its_base_is_freed() -> None:
    x = torch.ones(100, dtype=torch.float64)

    with MemoryRecorder() as memory:
        base = x + 1.0
        view = base[:10]
        del base
        alive = memory.memory_allocated
        del view

    assert alive == 100 * FLOAT
    assert memory.memory_allocated == 0


def test_every_output_of_an_operation_is_counted() -> None:
    x = torch.rand(100, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

    with MemoryRecorder() as memory:
        values, indices = torch.sort(x)

    assert memory.memory_allocated == 100 * FLOAT + 100 * indices.element_size()
    assert values.shape == (100,)


def test_a_tensor_that_leaves_the_block_is_released_when_freed() -> None:
    with MemoryRecorder() as memory:
        y = torch.zeros(50, dtype=torch.float64)

    assert memory.memory_allocated == 50 * FLOAT
    del y
    assert memory.memory_allocated == 0


@pytest.mark.gpu
@pytest.mark.parametrize("chunk_size", [None, 16])
def test_the_peak_of_a_solve_agrees_with_the_cuda_allocator(
    chunk_size: int | None,
) -> None:
    # The caching allocator rounds every block up to a multiple of 512
    # bytes, so it reports slightly more.
    deviation_cost = MEAN_TARGET_GAME["coupling_deviation_cost"]
    problem = batched_problem(
        [
            replace(MEAN_TARGET, size=201, steps=10, coupling=(deviation_cost, weight))
            for weight in torch.linspace(-1.0, 1.0, 64).tolist()
        ]
    ).to("cuda")
    solver = FixedPointSolver(
        max_iter=2, tol=1e-300, check_interval=5, chunk_size=chunk_size
    )
    solver.solve(problem)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()

    with MemoryRecorder() as memory:
        solver.solve(problem)
    torch.cuda.synchronize()

    allocator = torch.cuda.max_memory_allocated() - before
    assert (
        memory.max_memory_allocated <= allocator <= 1.01 * memory.max_memory_allocated
    )


@pytest.mark.parametrize(
    ("dtype", "scale"),
    [
        (torch.float64, 0.35),
        (torch.float32, 0.35),
        (torch.float64, 3),
        (torch.float64, True),
        (torch.complex128, 0.5j),
    ],
)
def test_forward_mode_products_with_python_numbers_run_under_the_recorder(
    dtype: torch.dtype, scale: complex
) -> None:
    def scaled(x: torch.Tensor) -> torch.Tensor:
        return (x * scale).div(2.0)

    primal = torch.linspace(1.0, 2.0, 5).to(dtype)
    tangent = torch.ones_like(primal)
    expected = torch.func.jvp(scaled, (primal,), (tangent,))

    with OperationRecorder() as recorder:
        recorded = torch.func.jvp(scaled, (primal,), (tangent,))

    assert "aten::mul.Tensor" in recorder.names
    for value, reference in zip(recorded, expected, strict=True):
        assert value.dtype == reference.dtype
        assert torch.equal(value, reference)


def test_a_zero_tangent_has_one_operation_count_on_every_release() -> None:
    constant = torch.linspace(0.0, 1.0, 5)
    primal = torch.linspace(1.0, 2.0, 5)
    tangent = torch.ones(5)

    with OperationRecorder() as recorder:
        torch.func.jvp(lambda x: x + constant, (primal,), (tangent,))

    # The sum, the zero tangent of the constant, and the tangent of the sum.
    assert recorder.names == [
        "aten::add.Tensor",
        "aten::_efficientzerotensor",
        "aten::_to_copy",
    ]
    assert recorder.elements == 15
