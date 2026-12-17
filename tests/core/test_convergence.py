"""Tests for `meanflux.core.convergence`."""

import math

import pytest
import torch

from meanflux.core import ConvergenceStatus
from tests.fixture_types import HostSyncCounter, OperationCounter

TOL = 1e-12


def square_root(
    target: torch.Tensor, *, check_interval: int = 5, max_iter: int = 60
) -> tuple[torch.Tensor, ConvergenceStatus, int]:
    """Run Newton's iteration for the square root of every entry of `target`.

    Entries far from one take more steps, so scenarios converge at
    different iterations.

    Returns:
        The roots, the final status and the number of iterations run.
    """
    root = target.clone()
    status = ConvergenceStatus.start((root * root - target).abs(), tol=TOL)
    iterations = 0
    for iteration in range(max_iter):
        root = status.freeze(root, 0.5 * (root + target / root))
        status = status.update((root * root - target).abs(), tol=TOL)
        iterations += 1
        if status.should_stop(iteration, check_interval=check_interval):
            break
    return root, status, iterations


TARGETS = torch.tensor([1.0, 4.0, 2.0, 1e6, 0.25], dtype=torch.float64)


# Starting and updating.


def test_start_flags_the_scenarios_already_converged() -> None:
    residual = torch.tensor([0.0, 1e-14, 1.0, math.nan], dtype=torch.float64)

    status = ConvergenceStatus.start(residual, tol=TOL)

    assert status.converged.tolist() == [True, True, False, False]
    assert status.num_iterations.tolist() == [0, 0, 0, 0]
    assert status.num_iterations.dtype == torch.int64
    assert torch.equal(status.residual.nan_to_num(), residual.nan_to_num())


def test_start_detaches_the_residual() -> None:
    residual = torch.tensor([1.0, 2.0], requires_grad=True)

    status = ConvergenceStatus.start(residual * 2, tol=TOL)

    assert not status.residual.requires_grad


def test_a_single_problem_has_scalar_fields() -> None:
    status = ConvergenceStatus.start(torch.tensor(3.0), tol=TOL)

    assert status.converged.shape == status.num_iterations.shape == ()


def test_update_counts_only_the_scenarios_still_running() -> None:
    status = ConvergenceStatus.start(torch.tensor([0.0, 1.0, 1.0]), tol=0.5)

    status = status.update(torch.tensor([5.0, 0.1, 2.0]), tol=0.5)
    status = status.update(torch.tensor([5.0, 3.0, 0.2]), tol=0.5)

    assert status.converged.tolist() == [True, True, True]
    assert status.num_iterations.tolist() == [0, 1, 2]
    # A converged scenario keeps the residual it converged with.
    assert status.residual.tolist() == pytest.approx([0.0, 0.1, 0.2])


def test_nan_never_converges() -> None:
    status = ConvergenceStatus.start(torch.tensor([math.nan]), tol=TOL)

    for _ in range(3):
        status = status.update(torch.tensor([math.nan]), tol=TOL)

    assert not bool(status.converged.any())
    assert status.num_iterations.tolist() == [3]


# Freezing.


def test_freeze_keeps_converged_scenarios_over_trailing_dimensions() -> None:
    status = ConvergenceStatus.start(torch.tensor([0.0, 1.0]), tol=0.5)
    previous = torch.zeros(2, 3, 4)
    current = torch.ones(2, 3, 4)

    frozen = status.freeze(previous, current)

    assert torch.equal(frozen[0], previous[0])
    assert torch.equal(frozen[1], current[1])


def test_freeze_rejects_an_iterate_with_fewer_dimensions() -> None:
    status = ConvergenceStatus.start(torch.zeros(2, 3), tol=0.5)

    with pytest.raises(ValueError, match="at least 2 dimensions"):
        status.freeze(torch.zeros(3), torch.ones(3))


# Stopping.


@pytest.mark.parametrize("check_interval", [1, 3, 7, 50])
def test_results_do_not_depend_on_the_check_interval(check_interval: int) -> None:
    reference, reference_status, _ = square_root(TARGETS, check_interval=1)

    root, status, _ = square_root(TARGETS, check_interval=check_interval)

    assert torch.equal(root, reference)
    assert torch.equal(status.num_iterations, reference_status.num_iterations)
    assert torch.equal(status.residual, reference_status.residual)


def test_batched_solve_equals_looped_solves() -> None:
    root, status, _ = square_root(TARGETS)

    for index, target in enumerate(TARGETS):
        alone, alone_status, _ = square_root(target)
        assert torch.equal(root[index], alone)
        assert torch.equal(status.num_iterations[index], alone_status.num_iterations)


def test_scenarios_converge_at_their_own_iteration() -> None:
    _, status, iterations = square_root(TARGETS, check_interval=1)

    counts = status.num_iterations.tolist()
    assert len(set(counts)) > 2
    assert iterations == max(counts)
    assert bool(status.converged.all())


def test_should_stop_reads_the_host_only_at_checkpoints(
    host_sync_counter: HostSyncCounter,
) -> None:
    status = ConvergenceStatus.start(torch.tensor([0.0, 0.0]), tol=TOL)

    with host_sync_counter() as syncs:
        decisions = [status.should_stop(index, check_interval=4) for index in range(8)]

    assert decisions == [False, False, False, True, False, False, False, True]
    assert syncs == ["__bool__", "__bool__"]


def test_should_stop_waits_for_every_scenario() -> None:
    status = ConvergenceStatus.start(torch.tensor([0.0, 1.0]), tol=0.5)

    assert not status.should_stop(0, check_interval=1)


def test_a_solve_synchronises_once_per_checkpoint(
    host_sync_counter: HostSyncCounter,
) -> None:
    with host_sync_counter() as syncs:
        _, _, iterations = square_root(TARGETS, check_interval=5)

    assert len(syncs) == iterations // 5


def test_an_update_costs_five_operations(operation_counter: OperationCounter) -> None:
    status = ConvergenceStatus.start(torch.rand(64), tol=TOL)
    residual = torch.rand(64)

    with operation_counter() as operations:
        status.update(residual, tol=TOL)

    assert len(operations) == 5


# Function transforms.


def test_under_vmap_the_loop_runs_its_budget_and_matches_the_batch() -> None:
    mapped = torch.func.vmap(lambda target: square_root(target)[0])(TARGETS)

    assert torch.equal(mapped, square_root(TARGETS)[0])


def test_a_failed_read_outside_vmap_is_raised() -> None:
    status = ConvergenceStatus.start(torch.zeros(2, device="meta"), tol=TOL)

    with pytest.raises((RuntimeError, NotImplementedError)):
        status.should_stop(0, check_interval=1)


# Devices, dtypes and validation.


def test_fields_stay_on_the_device_of_the_residual(
    device: torch.device, dtype: torch.dtype
) -> None:
    residual = torch.rand(3, 2, device=device, dtype=dtype)

    status = ConvergenceStatus.start(residual, tol=0.5).update(residual / 2, tol=0.5)

    for field in (status.converged, status.num_iterations, status.residual):
        assert field.device.type == device.type
        assert field.shape == (3, 2)
    assert status.residual.dtype == dtype


def test_status_is_a_frozen_record() -> None:
    status = ConvergenceStatus.start(torch.zeros(2), tol=TOL)

    with pytest.raises(AttributeError):
        status.converged = torch.ones(2, dtype=torch.bool)  # type: ignore[misc]


@pytest.mark.parametrize(
    ("tol", "error"),
    [
        (0.0, ValueError),
        (-1.0, ValueError),
        (math.nan, ValueError),
        (True, TypeError),
        (torch.tensor(1e-8), TypeError),
    ],
)
def test_an_invalid_tolerance_is_rejected(tol: object, error: type[Exception]) -> None:
    with pytest.raises(error, match="tol"):
        ConvergenceStatus.start(torch.zeros(2), tol=tol)  # type: ignore[arg-type]
    status = ConvergenceStatus.start(torch.zeros(2), tol=TOL)
    with pytest.raises(error, match="tol"):
        status.update(torch.zeros(2), tol=tol)  # type: ignore[arg-type]


def test_an_integer_residual_is_rejected() -> None:
    with pytest.raises(TypeError, match="floating-point residual"):
        ConvergenceStatus.start(torch.zeros(2, dtype=torch.int64), tol=TOL)


@pytest.mark.parametrize(("value", "error"), [(0, ValueError), (2.0, TypeError)])
def test_an_invalid_check_interval_is_rejected(
    value: object, error: type[Exception]
) -> None:
    status = ConvergenceStatus.start(torch.zeros(2), tol=TOL)

    with pytest.raises(error, match="check_interval"):
        status.should_stop(0, check_interval=value)  # type: ignore[arg-type]


# The probe of the active transforms, which `should_stop` relies on.


def probe() -> list[bool]:
    """Return what both ways of reading the stack see, and `vmap_active`."""
    from meanflux.core import _transforms

    return [
        _transforms.vmap_active(),
        _transforms._walk_interpreter_stack() == _transforms._active_transforms(),
    ]


def test_vmap_is_detected_inside_vmap_only() -> None:
    seen: list[list[bool]] = []

    def record(value: torch.Tensor) -> torch.Tensor:
        seen.append(probe())
        return value

    torch.func.vmap(torch.func.grad(lambda x: record(x).sum()))(torch.ones(2, 3))

    assert probe() == [False, True]
    assert seen == [[True, True]]


def test_the_fallback_walk_is_used_without_get_interpreter_stack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torch._C import _functorch

    from meanflux.core import _transforms

    # Older releases of PyTorch, such as the minimum 2.2 that CI tests, have
    # no such function and take the walk anyway.
    monkeypatch.delattr(_functorch, "get_interpreter_stack", raising=False)
    seen: list[bool] = []

    def record(value: torch.Tensor) -> torch.Tensor:
        seen.append(_transforms.vmap_active())
        return value * 2

    result = torch.func.vmap(record)(torch.arange(3.0))

    assert seen == [True]
    assert not _transforms.vmap_active()
    # The walk pushes every layer back, so the transform finished normally.
    assert torch.equal(result, torch.arange(3.0) * 2)


def test_every_kind_of_transform_is_detected() -> None:
    from meanflux.core import _transforms

    seen: list[tuple[bool, bool]] = []

    def record(value: torch.Tensor) -> torch.Tensor:
        seen.append((_transforms.transform_active(), _transforms.vmap_active()))
        return value * value

    point = torch.tensor(1.5, dtype=torch.float64)
    torch.func.grad(record)(point)
    torch.func.jvp(record, (point,), (torch.ones_like(point),))
    torch.func.vmap(record)(point.expand(2))

    assert not _transforms.transform_active()
    assert seen == [(True, False), (True, False), (True, True)]
