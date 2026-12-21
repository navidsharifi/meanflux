"""Tests for `tools.operations`.

`MemoryRecorder` is tested here. The other recorders are pinned by their
doctests and by the budgets of the test suite that use them, and here only
where a PyTorch release needs a workaround.
"""

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
import torch
from torch.utils._pytree import tree_leaves

from meanflux import FixedPointSolver, NewtonSolver
from meanflux.core.solver_base import Solver
from tests.instances import MEAN_TARGET, MEAN_TARGET_GAME, batched_problem
from tools.operations import MemoryRecorder, OperationRecorder

FLOAT = torch.ones((), dtype=torch.float64).element_size()


def scaled_sine(x: torch.Tensor) -> torch.Tensor:
    """Return a function with a constant factor, whose tangent is a zero tensor."""
    return (x * 2.0).sin()


def total(x: torch.Tensor) -> torch.Tensor:
    """Return the sum of `scaled_sine`, a scalar to differentiate."""
    return scaled_sine(x).sum()


# Transforms of `torch.func` applied to a tensor of 100 numbers.
TRANSFORMS: dict[str, Callable[[torch.Tensor], Any]] = {
    "jvp": lambda x: torch.func.jvp(scaled_sine, (x,), (torch.ones_like(x),)),
    "vmap": lambda x: torch.func.vmap(scaled_sine)(x.reshape(10, 10)),
    "grad": torch.func.grad(total),
    "jacfwd": torch.func.jacfwd(scaled_sine),
    "jacrev": torch.func.jacrev(scaled_sine),
    "hessian": torch.func.hessian(total),
    "vmap of jvp": lambda x: torch.func.vmap(
        lambda row: torch.func.jvp(scaled_sine, (row,), (torch.ones_like(row),))
    )(x.reshape(10, 10)),
    "jvp of vmap": lambda x: torch.func.jvp(
        torch.func.vmap(scaled_sine),
        (x.reshape(10, 10),),
        (torch.ones(10, 10, dtype=x.dtype),),
    ),
}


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


def test_an_efficient_zero_tensor_allocates_nothing() -> None:
    # The tangent of a constant in forward mode. It has a shape and no
    # memory, and the first operation that needs its numbers allocates them.
    x = torch.ones(100, dtype=torch.float64)

    with MemoryRecorder() as memory:
        zero = torch._efficientzerotensor(100, dtype=torch.float64)
        before = memory.max_memory_allocated
        dense = zero + x

    assert zero._is_zerotensor()
    assert before == 0
    assert memory.max_memory_allocated == 100 * FLOAT
    del dense
    assert memory.memory_allocated == 0


@pytest.mark.parametrize("name", sorted(TRANSFORMS))
def test_a_transform_of_torch_func_runs_under_the_recorder(name: str) -> None:
    # What is left alive after the block is the storage of the outputs,
    # whatever the transform allocated on the way.
    x = torch.linspace(0.0, 1.0, 100, dtype=torch.float64)
    expected = tree_leaves(TRANSFORMS[name](x))

    with MemoryRecorder() as memory:
        recorded = tree_leaves(TRANSFORMS[name](x))

    assert len(recorded) == len(expected)
    for value, reference in zip(recorded, expected, strict=True):
        assert torch.equal(value, reference)
    assert memory.memory_allocated == sum(value.numel() for value in recorded) * FLOAT
    assert memory.max_memory_allocated >= memory.memory_allocated
    del recorded, value
    assert memory.memory_allocated == 0


def test_a_forward_mode_product_counts_the_primal_and_the_tangent() -> None:
    # The peak of a forward-mode product of one operation is a small
    # multiple of its two outputs, the copies of its derivative formula
    # included.
    x = torch.linspace(0.0, 1.0, 1000, dtype=torch.float64)
    tangent = torch.ones_like(x)

    with MemoryRecorder() as plain:
        primal = torch.sin(x)
    with MemoryRecorder() as forward:
        outputs = torch.func.jvp(torch.sin, (x,), (tangent,))

    assert plain.max_memory_allocated == 1000 * FLOAT
    assert forward.memory_allocated == 2000 * FLOAT
    assert 2000 * FLOAT <= forward.max_memory_allocated <= 4000 * FLOAT
    assert torch.equal(outputs[0], primal)


def kinked(x: torch.Tensor) -> torch.Tensor:
    """Return a function with a kink, a constant factor and a constant term."""
    return torch.where(x > 0.5, (x * 2.0).sin(), x.square()) + 1.0


@pytest.mark.gpu
def test_the_peak_of_a_forward_mode_product_equals_that_of_the_cuda_allocator() -> None:
    # 65536 doubles are a multiple of the 512 bytes that the caching
    # allocator rounds a block to, and under the 1 MiB from which it may
    # hand out a larger free block whole. Every block then has the size
    # that was asked for, and the two peaks are the same number.
    x = torch.linspace(0.0, 1.0, 65536, dtype=torch.float64, device="cuda")
    tangent = torch.ones_like(x)
    torch.func.jvp(kinked, (x,), (tangent,))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()

    with MemoryRecorder() as memory:
        outputs = torch.func.jvp(kinked, (x,), (tangent,))
    torch.cuda.synchronize()

    assert memory.max_memory_allocated == torch.cuda.max_memory_allocated() - before
    assert memory.memory_allocated == torch.cuda.memory_allocated() - before
    assert outputs[0].shape == x.shape


SOLVERS: dict[str, tuple[Solver[Any, Any], float]] = {
    "fixed point": (FixedPointSolver(max_iter=2, tol=1e-300, check_interval=5), 1.01),
    "fixed point in chunks": (
        FixedPointSolver(max_iter=2, tol=1e-300, check_interval=5, chunk_size=16),
        1.01,
    ),
    # Forward-mode products through the drifts and the coupling cost.
    # Measured 1.018: one free block of 1.7 MB handed out whole for a
    # trajectory of 1.1 MB.
    "newton": (NewtonSolver(max_iter=2, tol=1e-300, check_interval=5), 1.05),
}


@pytest.mark.gpu
@pytest.mark.parametrize("name", sorted(SOLVERS))
def test_the_peak_of_a_solve_agrees_with_the_cuda_allocator(name: str) -> None:
    # The caching allocator rounds every block up to a multiple of 512
    # bytes, and it hands out a free block of more than 1 MiB whole when
    # what is left of it would be under 1 MiB, so it reports slightly more.
    deviation_cost = MEAN_TARGET_GAME["coupling_deviation_cost"]
    problem = batched_problem(
        [
            replace(MEAN_TARGET, size=201, steps=10, coupling=(deviation_cost, weight))
            for weight in torch.linspace(-1.0, 1.0, 64).tolist()
        ]
    ).to("cuda")
    solver, excess = SOLVERS[name]
    solver.solve(problem)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()

    with MemoryRecorder() as memory:
        solver.solve(problem)
    torch.cuda.synchronize()

    allocator = torch.cuda.max_memory_allocated() - before
    assert (
        memory.max_memory_allocated <= allocator <= excess * memory.max_memory_allocated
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
