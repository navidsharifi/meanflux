"""Tests for `meanflux.core.hamiltonian_base`.

The properties here hold for every Hamiltonian of MeanFlux, so each test
runs over all concrete classes. Formulas of a single class are tested in
`tests/hamiltonians/`.
"""

from collections.abc import Callable

import pytest
import torch
from torch import nn
from torch.autograd import gradcheck, gradgradcheck

from meanflux import (
    Grid,
    Hamiltonian,
    LinearQuadraticHamiltonian,
    OrderRateHamiltonian,
)
from meanflux.numerics import one_sided_differences, upwind_generator
from tests.fixture_types import HostSyncCounter, OperationCounter
from tests.oracles import (
    dense_tridiagonal,
    engquist_osher_integral,
    legendre_hamiltonian,
)
from tests.tolerances import rounding_tolerance

ORDERING = (1.0, 2.0, 0.5)


def order_rate() -> OrderRateHamiltonian:
    return OrderRateHamiltonian(
        torch.tensor(ORDERING, dtype=torch.float64),
        torch.tensor([0.1, 0.3, 0.2], dtype=torch.float64),
        torch.tensor([1.0, 2.0, 4.0], dtype=torch.float64),
    )


def linear_quadratic() -> LinearQuadraticHamiltonian:
    return LinearQuadraticHamiltonian(
        torch.tensor(ORDERING, dtype=torch.float64),
        torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64),
        torch.tensor([0.0, 1.0, -1.0], dtype=torch.float64),
    )


FACTORIES: dict[str, tuple[Callable[[], Hamiltonian], bool]] = {
    "order_rate": (order_rate, True),
    "linear_quadratic": (linear_quadratic, False),
}
"""Every concrete Hamiltonian, and whether its orders are nonnegative."""


@pytest.fixture(params=sorted(FACTORIES))
def kind(request: pytest.FixtureRequest) -> str:
    name: str = request.param
    return name


def node_inputs(seed: int = 0, size: int = 9) -> tuple[torch.Tensor, ...]:
    """Return momenta of 3 nodes and their demands and fill factors."""
    generator = torch.Generator().manual_seed(seed)
    momentum = 8.0 * torch.rand(3, size, generator=generator, dtype=torch.float64) - 4.0
    demand = 3.0 * torch.rand(3, generator=generator, dtype=torch.float64)
    fill = 0.2 + 0.8 * torch.rand(3, generator=generator, dtype=torch.float64)
    return momentum, demand, fill


def running_cost(
    kind: str, hamiltonian: Hamiltonian, points: torch.Tensor
) -> torch.Tensor:
    """Return the running cost of the module description at `points`."""
    if isinstance(hamiltonian, OrderRateHamiltonian):
        holding = hamiltonian.holding_cost[:, None]
        backlog = hamiltonian.backlog_cost[:, None]
        return holding * points.clamp(min=0) + backlog * (-points).clamp(min=0)
    assert isinstance(hamiltonian, LinearQuadraticHamiltonian), kind
    deviation = points - hamiltonian.target[:, None]
    return 0.5 * hamiltonian.deviation_cost[:, None] * deviation**2


# Agreement with independent references.


def test_hamiltonian_is_an_abstract_module() -> None:
    assert issubclass(Hamiltonian, nn.Module)
    with pytest.raises(TypeError, match="abstract"):
        Hamiltonian()  # type: ignore[abstract]


def test_forward_matches_the_legendre_transform(kind: str) -> None:
    factory, nonnegative = FACTORIES[kind]
    hamiltonian = factory()
    momentum, demand, fill = node_inputs(seed=1, size=7)
    points = torch.linspace(-2.0, 3.0, 7, dtype=torch.float64)

    value = hamiltonian(points, momentum, demand, fill)

    expected = torch.tensor(
        [
            [
                legendre_hamiltonian(
                    float(momentum[node, index]),
                    demand=float(demand[node]),
                    fill_factor=float(fill[node]),
                    ordering_cost=ORDERING[node],
                    nonnegative_orders=nonnegative,
                )[0]
                for index in range(7)
            ]
            for node in range(3)
        ],
        dtype=torch.float64,
    ) - running_cost(kind, hamiltonian, points)
    torch.testing.assert_close(value, expected, rtol=1e-10, atol=1e-10)


def test_order_rate_is_the_maximiser_of_the_legendre_transform(kind: str) -> None:
    factory, nonnegative = FACTORIES[kind]
    momentum, _, fill = node_inputs(seed=2, size=7)

    rate = factory().order_rate(momentum, fill)

    expected = torch.tensor(
        [
            [
                legendre_hamiltonian(
                    float(momentum[node, index]),
                    demand=0.0,
                    fill_factor=float(fill[node]),
                    ordering_cost=ORDERING[node],
                    nonnegative_orders=nonnegative,
                )[1]
                for index in range(7)
            ]
            for node in range(3)
        ],
        dtype=torch.float64,
    )
    torch.testing.assert_close(rate, expected, rtol=0.0, atol=1e-6)


def test_momentum_derivative_is_the_gradient_of_forward(kind: str) -> None:
    hamiltonian = FACTORIES[kind][0]()
    momentum, demand, fill = node_inputs(seed=3)
    momentum.requires_grad_()
    points = torch.zeros(9, dtype=torch.float64)

    (gradient,) = torch.autograd.grad(
        hamiltonian(points, momentum, demand, fill).sum(), momentum
    )

    torch.testing.assert_close(
        hamiltonian.momentum_derivative(momentum.detach(), demand, fill), gradient
    )


def test_numerical_hamiltonian_is_consistent(kind: str) -> None:
    hamiltonian = FACTORIES[kind][0]()
    momentum, demand, fill = node_inputs(seed=4)
    points = torch.linspace(-1.0, 1.0, 9, dtype=torch.float64)

    value = hamiltonian.numerical_hamiltonian(momentum, momentum, demand, fill)

    expected = hamiltonian(points, momentum, demand, fill) + running_cost(
        kind, hamiltonian, points
    )
    torch.testing.assert_close(value, expected, rtol=1e-13, atol=1e-13)


def test_numerical_hamiltonian_matches_the_engquist_osher_integrals(kind: str) -> None:
    factory, nonnegative = FACTORIES[kind]
    hamiltonian = factory()
    forward, demand, fill = node_inputs(seed=5, size=6)
    backward = node_inputs(seed=6, size=6)[0]

    value = hamiltonian.numerical_hamiltonian(forward, backward, demand, fill)

    expected = []
    for node in range(3):

        def slope(momentum: float, node: int = node) -> float:
            tensor = torch.full((3, 1), momentum, dtype=torch.float64)
            return float(hamiltonian.momentum_derivative(tensor, demand, fill)[node, 0])

        def momentum_part(momentum: float, node: int = node) -> float:
            return legendre_hamiltonian(
                momentum,
                demand=float(demand[node]),
                fill_factor=float(fill[node]),
                ordering_cost=ORDERING[node],
                nonnegative_orders=nonnegative,
            )[0]

        expected.append(
            [
                engquist_osher_integral(
                    slope,
                    momentum_part,
                    float(forward[node, index]),
                    float(backward[node, index]),
                )
                for index in range(6)
            ]
        )
    torch.testing.assert_close(
        value, torch.tensor(expected, dtype=torch.float64), rtol=1e-9, atol=1e-9
    )


# Monotonicity and the link to the upwind generator.


@pytest.mark.parametrize("seed", range(5))
def test_numerical_hamiltonian_is_monotone(kind: str, seed: int) -> None:
    hamiltonian = FACTORIES[kind][0]()
    forward, demand, fill = node_inputs(seed=seed, size=50)
    backward = node_inputs(seed=seed + 100, size=50)[0]
    forward.requires_grad_()
    backward.requires_grad_()

    value = hamiltonian.numerical_hamiltonian(forward, backward, demand, fill)
    forward_slope, backward_slope = torch.autograd.grad(
        value.sum(), (forward, backward)
    )

    # Autograd forms the slope in q2 as a difference of two paths, which
    # rounds to a few ulps below zero. The drifts are exactly nonnegative.
    margin = rounding_tolerance(torch.float64, multiple=10) * float(
        backward_slope.abs().max()
    )
    assert bool((forward_slope <= margin).all())
    assert bool((backward_slope >= -margin).all())
    upward, downward = hamiltonian.upwind_drifts(
        forward.detach(), backward.detach(), demand, fill
    )
    assert bool((upward >= 0).all())
    assert bool((downward >= 0).all())


def test_upwind_drifts_are_the_partial_derivatives_of_g(kind: str) -> None:
    hamiltonian = FACTORIES[kind][0]()
    forward, demand, fill = node_inputs(seed=7, size=40)
    backward = node_inputs(seed=8, size=40)[0]
    forward.requires_grad_()
    backward.requires_grad_()

    value = hamiltonian.numerical_hamiltonian(forward, backward, demand, fill)
    forward_slope, backward_slope = torch.autograd.grad(
        value.sum(), (forward, backward)
    )
    upward, downward = hamiltonian.upwind_drifts(
        forward.detach(), backward.detach(), demand, fill
    )

    torch.testing.assert_close(upward, -forward_slope, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(downward, backward_slope, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("fill_kind", ["tensor", "number", "zero"])
def test_joint_call_equals_the_separate_calls(kind: str, fill_kind: str) -> None:
    hamiltonian = FACTORIES[kind][0]()
    generator = torch.Generator().manual_seed(21)
    forward = torch.randn(4, 3, 11, generator=generator, dtype=torch.float64)
    backward = torch.randn(4, 3, 11, generator=generator, dtype=torch.float64)
    demand = torch.rand(4, 3, generator=generator, dtype=torch.float64)
    fills: dict[str, torch.Tensor | float] = {
        "tensor": torch.rand(3, generator=generator, dtype=torch.float64),
        "number": 0.5,
        "zero": torch.zeros(3, dtype=torch.float64),
    }
    fill = fills[fill_kind]

    value, upward, downward = hamiltonian.numerical_hamiltonian_and_drifts(
        forward, backward, demand, fill
    )

    assert torch.equal(
        value, hamiltonian.numerical_hamiltonian(forward, backward, demand, fill)
    )
    separate = hamiltonian.upwind_drifts(forward, backward, demand, fill)
    assert torch.equal(upward, separate[0])
    assert torch.equal(downward, separate[1])


def test_linearised_scheme_is_the_upwind_generator(kind: str) -> None:
    hamiltonian = FACTORIES[kind][0]()
    grid = Grid(lower=-3.0, upper=3.0, size=31)
    points = grid.points(dtype=torch.float64)
    values = torch.stack([torch.sin(points), points**2 / 4, torch.cos(2 * points)])
    direction = torch.randn(3, 31, generator=torch.Generator().manual_seed(9)).double()
    demand = torch.tensor([1.0, 0.5, 2.0], dtype=torch.float64)

    def discrete(u: torch.Tensor) -> torch.Tensor:
        forward, backward = one_sided_differences(u, spacing=grid.spacing)
        return hamiltonian.numerical_hamiltonian(forward, backward, demand)

    tangent = torch.func.jvp(discrete, (values,), (direction,))[1]

    forward, backward = one_sided_differences(values, spacing=grid.spacing)
    upward, downward = hamiltonian.upwind_drifts(forward, backward, demand)
    generator = dense_tridiagonal(
        *upwind_generator(
            upward,
            downward,
            torch.zeros(3, 1, dtype=torch.float64),
            spacing=grid.spacing,
        )
    )
    # Away from the ends, the derivative of g in the direction v is -A v.
    expected = -(generator @ direction.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(
        tangent[:, 1:-1], expected[:, 1:-1], rtol=1e-12, atol=1e-12
    )


def test_without_fill_values_and_gradients_stay_finite(kind: str) -> None:
    hamiltonian = FACTORIES[kind][0]()
    forward, demand, _ = node_inputs(seed=10)
    backward = node_inputs(seed=11)[0]
    fill = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    forward.requires_grad_()

    value = hamiltonian.numerical_hamiltonian(forward, backward, demand, fill)
    upward, downward = hamiltonian.upwind_drifts(forward, backward, demand, fill)
    gradients = torch.autograd.grad(value.sum(), (forward, fill))

    assert bool(value.isfinite().all())
    assert all(bool(gradient.isfinite().all()) for gradient in gradients)
    # Nothing is ordered, so the state only drifts down with the demand.
    assert not upward.any()
    torch.testing.assert_close(downward, demand[:, None].expand(3, 9))


# Shapes, devices and dtypes.


def test_per_node_inputs_broadcast_over_scenarios_and_the_grid(kind: str) -> None:
    hamiltonian = FACTORIES[kind][0]()
    generator = torch.Generator().manual_seed(12)
    momentum = torch.randn(4, 3, 11, generator=generator, dtype=torch.float64)
    demand = torch.rand(4, 3, generator=generator, dtype=torch.float64)

    value = hamiltonian.numerical_hamiltonian(momentum, momentum.flip(-1), demand)
    joint = hamiltonian.numerical_hamiltonian_and_drifts(
        momentum, momentum.flip(-1), demand
    )

    assert value.shape == (4, 3, 11)
    for scenario in range(4):
        inputs = (momentum[scenario], momentum[scenario].flip(-1), demand[scenario])
        looped = hamiltonian.numerical_hamiltonian(*inputs)
        assert torch.equal(value[scenario], looped)
        looped_joint = hamiltonian.numerical_hamiltonian_and_drifts(*inputs)
        for batched, single in zip(joint, looped_joint, strict=True):
            assert torch.equal(batched[scenario], single)


def test_methods_preserve_device_and_dtype(
    kind: str, device: torch.device, dtype: torch.dtype
) -> None:
    hamiltonian = FACTORIES[kind][0]().to(device=device, dtype=dtype)
    momentum = torch.randn(3, 5, device=device, dtype=dtype)
    demand = torch.ones(3, device=device, dtype=dtype)
    points = torch.linspace(-1.0, 1.0, 5, device=device, dtype=dtype)

    results = [
        hamiltonian(points, momentum, demand),
        hamiltonian.momentum_derivative(momentum, demand),
        hamiltonian.order_rate(momentum),
        hamiltonian.running_cost(Grid(lower=-1.0, upper=1.0, size=5)),
        hamiltonian.numerical_hamiltonian(momentum, momentum, demand),
        *hamiltonian.upwind_drifts(momentum, momentum, demand),
        *hamiltonian.numerical_hamiltonian_and_drifts(momentum, momentum, demand),
    ]

    for result in results:
        assert result.shape == (3, 5)
        assert result.device.type == device.type
        assert result.dtype == dtype


def test_half_precision_is_computed_in_float32(
    kind: str, half_dtype: torch.dtype
) -> None:
    hamiltonian = FACTORIES[kind][0]()
    momentum, demand, _ = node_inputs(seed=13)
    half = hamiltonian.to(half_dtype)

    value = half.numerical_hamiltonian(
        momentum.to(half_dtype), momentum.flip(-1).to(half_dtype), demand.to(half_dtype)
    )

    reference = (
        FACTORIES[kind][0]()
        .to(half_dtype)
        .float()
        .numerical_hamiltonian(
            momentum.to(half_dtype).float(),
            momentum.flip(-1).to(half_dtype).float(),
            demand.to(half_dtype).float(),
        )
    )
    assert value.dtype == half_dtype
    assert torch.equal(value, reference.to(half_dtype))
    joint = half.numerical_hamiltonian_and_drifts(
        momentum.to(half_dtype), momentum.flip(-1).to(half_dtype), demand.to(half_dtype)
    )
    assert all(result.dtype == half_dtype for result in joint)
    assert torch.equal(joint[0], value)


# Gradients and function transforms.


@pytest.mark.parametrize(
    "method",
    ["numerical_hamiltonian", "upwind_drifts", "numerical_hamiltonian_and_drifts"],
)
def test_methods_pass_the_gradient_checks(kind: str, method: str) -> None:
    cls = type(FACTORIES[kind][0]())
    forward, demand, fill = node_inputs(seed=14, size=5)
    backward = node_inputs(seed=15, size=5)[0]
    coefficients = [
        torch.tensor(ORDERING, dtype=torch.float64),
        torch.tensor([0.3, 0.5, 0.7], dtype=torch.float64),
        torch.tensor([1.0, 2.0, 0.5], dtype=torch.float64),
    ]
    inputs = tuple(
        tensor.clone().requires_grad_()
        for tensor in (forward, backward, demand, fill, *coefficients)
    )

    def evaluate(*tensors: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        module = cls(*tensors[4:])
        result: torch.Tensor | tuple[torch.Tensor, ...] = getattr(module, method)(
            *tensors[:4]
        )
        return result

    assert gradcheck(evaluate, inputs, check_forward_ad=True)
    assert gradgradcheck(evaluate, inputs)


def test_gradient_reaches_a_coefficient_given_as_a_parameter(kind: str) -> None:
    cls = type(FACTORIES[kind][0]())
    cost = nn.Parameter(torch.tensor(ORDERING, dtype=torch.float64))
    hamiltonian = cls(cost, 0.5, 1.0, dtype=torch.float64)
    momentum, demand, fill = node_inputs(seed=16)

    hamiltonian.numerical_hamiltonian(
        momentum, momentum.flip(-1), demand, fill
    ).sum().backward()

    assert dict(hamiltonian.named_parameters()) == {"ordering_cost": cost}
    assert cost.grad is not None
    assert bool(cost.grad.isfinite().all())


def test_numerical_hamiltonian_under_vmap_equals_the_batched_call(kind: str) -> None:
    hamiltonian = FACTORIES[kind][0]()
    momentum = torch.randn(
        5, 3, 7, generator=torch.Generator().manual_seed(17)
    ).double()
    demand = torch.rand(5, 3, generator=torch.Generator().manual_seed(18)).double()

    mapped = torch.func.vmap(
        lambda q, d: hamiltonian.numerical_hamiltonian(q, q.flip(-1), d)
    )(momentum, demand)

    torch.testing.assert_close(
        mapped,
        hamiltonian.numerical_hamiltonian(momentum, momentum.flip(-1), demand),
        rtol=1e-15,
        atol=1e-15,
    )


def test_joint_call_under_vmap_equals_the_batched_call(kind: str) -> None:
    hamiltonian = FACTORIES[kind][0]()
    momentum = torch.randn(
        5, 3, 7, generator=torch.Generator().manual_seed(22)
    ).double()
    demand = torch.rand(5, 3, generator=torch.Generator().manual_seed(23)).double()

    mapped = torch.func.vmap(
        lambda q, d: hamiltonian.numerical_hamiltonian_and_drifts(q, q.flip(-1), d)
    )(momentum, demand)

    batched = hamiltonian.numerical_hamiltonian_and_drifts(
        momentum, momentum.flip(-1), demand
    )
    for result, expected in zip(mapped, batched, strict=True):
        torch.testing.assert_close(result, expected, rtol=1e-15, atol=1e-15)


# Budgets.


def test_methods_never_synchronise(
    kind: str, host_sync_counter: HostSyncCounter
) -> None:
    hamiltonian = FACTORIES[kind][0]()
    momentum, demand, fill = node_inputs(seed=19)
    momentum.requires_grad_()

    with host_sync_counter() as syncs:
        value = hamiltonian.numerical_hamiltonian(
            momentum, momentum.flip(-1), demand, fill
        )
        hamiltonian.upwind_drifts(momentum, momentum.flip(-1), demand, fill)
        joint = hamiltonian.numerical_hamiltonian_and_drifts(
            momentum, momentum.flip(-1), demand, fill
        )
        hamiltonian.running_cost(Grid(lower=-1.0, upper=1.0, size=9))
        hamiltonian.order_rate(momentum, fill)
        torch.autograd.grad(value.sum() + joint[0].sum(), momentum)

    assert syncs == []


OPERATIONS = {
    ("order_rate", "numerical_hamiltonian"): 40,
    ("order_rate", "upwind_drifts"): 27,
    ("order_rate", "numerical_hamiltonian_and_drifts"): 47,
    ("linear_quadratic", "numerical_hamiltonian"): 31,
    ("linear_quadratic", "upwind_drifts"): 21,
    ("linear_quadratic", "numerical_hamiltonian_and_drifts"): 38,
}
"""Tensor operations of one call on 3 nodes of 401 points with a fill tensor."""


def count_operations(
    kind: str, method: str, operation_counter: OperationCounter
) -> int:
    hamiltonian = FACTORIES[kind][0]()
    momentum, demand, fill = node_inputs(seed=20, size=401)
    with operation_counter() as operations:
        getattr(hamiltonian, method)(momentum, momentum.flip(-1), demand, fill)
    return len(operations)


@pytest.mark.parametrize(("kind_name", "method"), sorted(OPERATIONS))
def test_operation_counts_are_fixed(
    kind_name: str, method: str, operation_counter: OperationCounter
) -> None:
    count = count_operations(kind_name, method, operation_counter)

    assert count == OPERATIONS[kind_name, method]


@pytest.mark.parametrize(
    "method",
    ["numerical_hamiltonian", "upwind_drifts", "numerical_hamiltonian_and_drifts"],
)
def test_methods_use_no_fused_operation(
    kind: str, method: str, operation_counter: OperationCounter
) -> None:
    hamiltonian = FACTORIES[kind][0]()
    momentum, demand, fill = node_inputs(seed=24)

    with operation_counter() as operations:
        getattr(hamiltonian, method)(momentum, momentum.flip(-1), demand, fill)

    # The vector and the scalar path of a fused kernel may round differently,
    # and which elements take which path depends on the length of the tensor.
    # On Apple silicon that broke the bit equality of batched and looped
    # calls, which `test_per_node_inputs_broadcast_over_scenarios_and_the_grid`
    # asserts.
    fused = [name for name in operations if "addcmul" in name or "addcdiv" in name]
    assert fused == []


def test_joint_call_costs_fewer_operations_than_the_separate_calls(
    kind: str, operation_counter: OperationCounter
) -> None:
    joint = count_operations(
        kind, "numerical_hamiltonian_and_drifts", operation_counter
    )
    separate = count_operations(
        kind, "numerical_hamiltonian", operation_counter
    ) + count_operations(kind, "upwind_drifts", operation_counter)

    # One preparation of the per-node quantities and one slope per
    # difference, instead of two of each.
    assert joint < 0.75 * separate


# Coefficients.


def test_coefficients_given_as_numbers_take_the_dtype_and_device(kind: str) -> None:
    cls = type(FACTORIES[kind][0]())

    hamiltonian = cls(1.0, 0.5, 2.0, dtype=torch.float64, device="cpu")

    assert all(buffer.dtype == torch.float64 for buffer in hamiltonian.buffers())
    assert list(hamiltonian.parameters()) == []


def test_coefficients_given_as_tensors_are_registered_as_they_are(kind: str) -> None:
    cls = type(FACTORIES[kind][0]())
    costs = torch.tensor([1.0, 2.0])

    hamiltonian = cls(costs, 0.5, 2.0)

    assert hamiltonian.ordering_cost is costs


def test_coefficients_of_different_dtypes_are_rejected(kind: str) -> None:
    cls = type(FACTORIES[kind][0]())

    with pytest.raises(TypeError, match="one dtype"):
        cls(torch.tensor(1.0), torch.tensor(0.5, dtype=torch.float64), 2.0)


def test_integer_coefficients_are_rejected(kind: str) -> None:
    cls = type(FACTORIES[kind][0]())

    with pytest.raises(TypeError, match="floating-point"):
        cls(torch.tensor(1), torch.tensor(1), torch.tensor(2))


def test_coefficients_on_different_devices_are_rejected(kind: str) -> None:
    cls = type(FACTORIES[kind][0]())

    with pytest.raises(ValueError, match="one device"):
        cls(torch.tensor(1.0), torch.tensor(0.5, device="meta"), torch.tensor(2.0))


def test_coefficient_shapes_that_do_not_broadcast_are_rejected(kind: str) -> None:
    cls = type(FACTORIES[kind][0]())

    with pytest.raises(ValueError, match="broadcast"):
        cls(torch.ones(2), torch.ones(3), 1.0)


def test_a_coefficient_that_is_not_a_number_is_rejected(kind: str) -> None:
    cls = type(FACTORIES[kind][0]())

    with pytest.raises(TypeError, match="ordering_cost"):
        cls("1.0", 0.5, 2.0)
    with pytest.raises(ValueError, match="finite"):
        cls(float("nan"), 0.5, 2.0)


@pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), float("nan")])
def test_validation_requires_a_positive_ordering_cost(kind: str, value: float) -> None:
    cls = type(FACTORIES[kind][0]())

    with pytest.raises(ValueError, match="ordering_cost to be finite and positive"):
        cls(torch.tensor(value), 0.5, 2.0, validate=True)
    cls(torch.tensor(value), 0.5, 2.0)


def test_validation_requires_a_nonnegative_second_coefficient(kind: str) -> None:
    cls = type(FACTORIES[kind][0]())
    name = "holding_cost" if kind == "order_rate" else "deviation_cost"

    with pytest.raises(ValueError, match=f"{name} to be finite and nonnegative"):
        cls(1.0, torch.tensor(-0.5), 2.0, validate=True)
    cls(1.0, torch.tensor(0.0), 2.0, validate=True)


def test_validation_synchronises_once_per_coefficient(
    kind: str, host_sync_counter: HostSyncCounter
) -> None:
    cls = type(FACTORIES[kind][0]())

    with host_sync_counter() as syncs:
        cls(1.0, 0.5, 2.0, validate=True)

    assert syncs == ["__bool__"] * 3
