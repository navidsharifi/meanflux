"""Contract tests shared by every `torch.nn.Module` of MeanFlux.

The layout follows the shared module tests of PyTorch: `module_db` lists
each module class with the instances to test (as `module_db` in
`torch.testing._internal.common_modules`), and one generic test per rule
runs over all of them (as `test/test_modules.py`). A completeness test
fails when a concrete public module class has no entry, so a new module
cannot skip the contract.

The rules are those of `CONTRIBUTING.md`:

- each tensor is registered by exactly one module, so that `.to()` never
  leaves two copies behind;
- every buffer and parameter has a class-level annotation, which mypy
  needs because it cannot read a type from `register_buffer`;
- `forward` writes no buffer, parameter or attribute;
- `.to()` moves every tensor, and changes the dtype of floating-point
  tensors only.

Each check is also run on small modules that break its rule, so that a
check which can never fail is caught.
"""

import importlib
import inspect
import itertools
import pkgutil
import typing
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import pytest
import torch
from torch import nn

import meanflux
from meanflux import (
    FiniteHorizonProblem,
    FixedPointSolver,
    Grid,
    LinearQuadraticHamiltonian,
    MeanTargetCouplingCost,
    OrderRateHamiltonian,
    SupplyNetwork,
    TimeGrid,
)


@dataclass(frozen=True)
class ModuleInput:
    """One instance of a module and, when the module computes, its inputs.

    Attributes:
        constructor: Builds the instance on the device it was created for.
        forward_input: Positional arguments of `forward`, or `None` for a
            module without `forward`.
        forward_kwargs: Keyword arguments of `forward`.
        desc: Short description, used in the test id.
    """

    constructor: Callable[[], nn.Module]
    forward_input: tuple[object, ...] | None = None
    forward_kwargs: Mapping[str, object] = field(default_factory=dict)
    desc: str = ""


@dataclass(frozen=True)
class ModuleInfo:
    """A module class of MeanFlux and the instances its contract tests use.

    Attributes:
        module_cls: The class under test.
        module_inputs_func: Returns the instances to test on a device.
    """

    module_cls: type[nn.Module]
    module_inputs_func: Callable[[torch.device], list[ModuleInput]]


def module_inputs_supply_network(device: torch.device) -> list[ModuleInput]:
    return [
        ModuleInput(lambda: SupplyNetwork([None], device=device), desc="single"),
        ModuleInput(lambda: SupplyNetwork.serial(4, device=device), desc="serial"),
        ModuleInput(
            lambda: SupplyNetwork.distribution([2, 3], device=device),
            desc="distribution",
        ),
    ]


def hamiltonian_input(device: torch.device) -> tuple[object, ...]:
    """Return points, momenta and demands of three nodes on nine points."""
    points = torch.linspace(-2.0, 2.0, 9, device=device)
    momentum = torch.linspace(-3.0, 3.0, 9, device=device).expand(3, 9)
    return points, momentum, torch.tensor([1.0, 2.0, 0.0], device=device)


def module_inputs_order_rate_hamiltonian(device: torch.device) -> list[ModuleInput]:
    costs = torch.tensor([1.0, 2.0, 4.0], device=device)
    return [
        ModuleInput(
            lambda: OrderRateHamiltonian(costs.clone(), 0.1, 1.0, device=device),
            forward_input=hamiltonian_input(device),
            desc="buffers",
        ),
        ModuleInput(
            lambda: OrderRateHamiltonian(
                nn.Parameter(costs.clone()),
                nn.Parameter(torch.tensor(0.1, device=device)),
                torch.ones(3, device=device),
            ),
            forward_input=hamiltonian_input(device),
            desc="parameters",
        ),
    ]


def module_inputs_linear_quadratic_hamiltonian(
    device: torch.device,
) -> list[ModuleInput]:
    return [
        ModuleInput(
            lambda: LinearQuadraticHamiltonian(1.0, 2.0, 0.5, device=device),
            forward_input=hamiltonian_input(device),
            desc="scalars",
        ),
        ModuleInput(
            lambda: LinearQuadraticHamiltonian(
                nn.Parameter(torch.ones(3, device=device)),
                torch.full((3,), 2.0, device=device),
                nn.Parameter(torch.zeros(3, device=device)),
            ),
            forward_input=hamiltonian_input(device),
            desc="parameters",
        ),
    ]


def module_inputs_mean_target_coupling_cost(
    device: torch.device,
) -> list[ModuleInput]:
    grid = Grid(lower=-2.0, upper=2.0, size=9)
    density = torch.full((3, 9), 0.25, device=device)
    return [
        ModuleInput(
            lambda: MeanTargetCouplingCost(2.0, 0.5, device=device),
            forward_input=(density,),
            forward_kwargs={"grid": grid},
            desc="scalars",
        ),
        ModuleInput(
            lambda: MeanTargetCouplingCost(
                nn.Parameter(torch.ones(3, device=device)),
                nn.Parameter(torch.full((3,), 0.5, device=device)),
            ),
            forward_input=(density,),
            forward_kwargs={"grid": grid},
            desc="parameters",
        ),
    ]


def module_inputs_finite_horizon_problem(device: torch.device) -> list[ModuleInput]:
    grid = Grid(lower=-2.0, upper=2.0, size=9)
    density = torch.full((9,), 0.25, device=device)

    def build(hamiltonian: nn.Module, **tensors: object) -> FiniteHorizonProblem:
        return FiniteHorizonProblem(
            hamiltonian=hamiltonian,  # type: ignore[arg-type]
            grid=grid,
            time_grid=TimeGrid(horizon=1.0, steps=4),
            initial_density=density.clone(),
            **tensors,  # type: ignore[arg-type]
        )

    return [
        ModuleInput(
            lambda: build(
                OrderRateHamiltonian(1.0, 0.1, 1.0, device=device),
                demand=2.0,
                volatility=0.5,
            ),
            desc="numbers",
        ),
        ModuleInput(
            lambda: build(
                LinearQuadraticHamiltonian(
                    nn.Parameter(torch.ones(2, 1, device=device)),
                    0.5,
                    0.0,
                    device=device,
                ),
                demand=nn.Parameter(torch.full((2, 1), 2.0, device=device)),
                volatility=torch.full((1,), 0.5, device=device),
                terminal_cost=torch.zeros(1, 9, device=device),
            ),
            desc="parameters",
        ),
        ModuleInput(
            lambda: build(
                LinearQuadraticHamiltonian(1.0, 0.5, 0.0, device=device),
                demand=2.0,
                volatility=0.5,
                coupling_cost=MeanTargetCouplingCost(
                    nn.Parameter(torch.ones(1, device=device)), 0.5, device=device
                ),
            ),
            desc="coupling",
        ),
    ]


def module_inputs_fixed_point_solver(device: torch.device) -> list[ModuleInput]:
    problems = module_inputs_finite_horizon_problem(device)
    return [
        ModuleInput(
            lambda: FixedPointSolver(max_iter=2),
            forward_input=(problems[2].constructor(),),
            desc="coupled",
        ),
        ModuleInput(
            lambda: FixedPointSolver(relaxation=0.5, max_iter=1),
            forward_input=(problems[1].constructor(),),
            desc="parameters",
        ),
    ]


module_db: list[ModuleInfo] = [
    ModuleInfo(
        FiniteHorizonProblem, module_inputs_func=module_inputs_finite_horizon_problem
    ),
    ModuleInfo(FixedPointSolver, module_inputs_func=module_inputs_fixed_point_solver),
    ModuleInfo(
        LinearQuadraticHamiltonian,
        module_inputs_func=module_inputs_linear_quadratic_hamiltonian,
    ),
    ModuleInfo(
        MeanTargetCouplingCost,
        module_inputs_func=module_inputs_mean_target_coupling_cost,
    ),
    ModuleInfo(
        OrderRateHamiltonian, module_inputs_func=module_inputs_order_rate_hamiltonian
    ),
    ModuleInfo(SupplyNetwork, module_inputs_func=module_inputs_supply_network),
]


def _cases() -> list[object]:
    """Return one pytest parameter per module input, named after the input."""
    return [
        pytest.param(info, index, id=f"{info.module_cls.__name__}-{module_input.desc}")
        for info in module_db
        for index, module_input in enumerate(
            info.module_inputs_func(torch.device("cpu"))
        )
    ]


def _module_input(info: ModuleInfo, index: int, device: torch.device) -> ModuleInput:
    return info.module_inputs_func(device)[index]


def _public_module_classes() -> set[type[nn.Module]]:
    """Return the concrete `nn.Module` classes exported by any namespace."""
    namespaces = [
        meanflux,
        *(
            importlib.import_module(module.name)
            for module in pkgutil.walk_packages(meanflux.__path__, prefix="meanflux.")
            if module.ispkg
        ),
    ]
    return {
        value
        for namespace in namespaces
        for name in namespace.__all__
        if inspect.isclass(value := getattr(namespace, name))
        and issubclass(value, nn.Module)
        and not inspect.isabstract(value)
    }


def _tensors(module: nn.Module) -> list[tuple[str, torch.Tensor]]:
    """Return every registration of a parameter or buffer, duplicates included."""
    return [
        *module.named_parameters(remove_duplicate=False),
        *module.named_buffers(remove_duplicate=False),
    ]


def shared_storages(module: nn.Module) -> list[tuple[str, str]]:
    """Return the pairs of registered tensors that share memory.

    A tensor registered twice, or a view registered next to its base, shares
    its storage with another registration. Empty tensors own no memory and
    are skipped, since their storages all report the address zero. Each pair
    is in alphabetical order.
    """
    owners: dict[int, str] = {}
    pairs: list[tuple[str, str]] = []
    for name, tensor in _tensors(module):
        if tensor.numel() == 0:
            continue
        address = tensor.untyped_storage().data_ptr()
        if address in owners:
            first, second = sorted((owners[address], name))
            pairs.append((first, second))
        else:
            owners[address] = name
    return pairs


def unannotated_tensors(module: nn.Module) -> list[str]:
    """Return the parameters and buffers without a tensor annotation on their class.

    A submodule from PyTorch, such as `nn.Linear`, follows the conventions
    of PyTorch and is skipped.
    """
    missing: list[str] = []
    for prefix, submodule in module.named_modules():
        cls = type(submodule)
        if cls.__module__.startswith("torch."):
            continue
        hints = typing.get_type_hints(cls)
        for name in itertools.chain(submodule._parameters, submodule._buffers):
            hint = hints.get(name)
            if not (inspect.isclass(hint) and issubclass(hint, torch.Tensor)):
                missing.append(f"{prefix}.{name}" if prefix else name)
    return missing


def _state(module: nn.Module) -> dict[str, tuple[int, int]]:
    """Record the identity and version of everything `forward` must not write.

    The version counter of a tensor increases with every in-place write,
    also one that stores the same values, so it detects writes that a
    comparison of values would miss.
    """
    state = {
        f"tensor {name}": (id(tensor), tensor._version)
        for name, tensor in _tensors(module)
    }
    for prefix, submodule in module.named_modules(remove_duplicate=False):
        state[f"module {prefix}"] = (id(submodule), 0)
        for key, value in vars(submodule).items():
            state[f"attribute {prefix}.{key}"] = (id(value), 0)
    return state


def state_changes(
    module: nn.Module,
    forward_input: tuple[object, ...],
    forward_kwargs: Mapping[str, object] | None = None,
) -> list[str]:
    """Call the module and return what its call added, replaced or wrote."""
    before = _state(module)
    module(*forward_input, **(forward_kwargs or {}))
    after = _state(module)
    return sorted(
        key for key in before.keys() | after.keys() if before.get(key) != after.get(key)
    )


def test_every_public_module_class_has_an_entry_in_the_module_db() -> None:
    covered = {info.module_cls for info in module_db}
    public = _public_module_classes()

    assert SupplyNetwork in public
    missing = sorted(cls.__name__ for cls in public - covered)
    assert not missing, f"add {missing} to module_db in tests/test_modules.py"


def test_module_db_builds_instances_of_the_listed_class() -> None:
    for info in module_db:
        module_inputs = info.module_inputs_func(torch.device("cpu"))
        assert module_inputs
        for module_input in module_inputs:
            assert type(module_input.constructor()) is info.module_cls


@pytest.mark.parametrize(("info", "index"), _cases())
def test_each_tensor_is_registered_once(
    info: ModuleInfo, index: int, device: torch.device
) -> None:
    module = _module_input(info, index, device).constructor()

    assert shared_storages(module) == []


@pytest.mark.parametrize(("info", "index"), _cases())
def test_every_tensor_is_annotated_on_its_class(info: ModuleInfo, index: int) -> None:
    module = _module_input(info, index, torch.device("cpu")).constructor()

    assert unannotated_tensors(module) == []


@pytest.mark.parametrize(("info", "index"), _cases())
def test_forward_writes_no_state(
    info: ModuleInfo, index: int, device: torch.device
) -> None:
    module_input = _module_input(info, index, device)
    module = module_input.constructor()

    if module_input.forward_input is None:
        assert type(module).forward is nn.Module.forward
        return
    assert (
        state_changes(module, module_input.forward_input, module_input.forward_kwargs)
        == []
    )


@pytest.mark.parametrize(("info", "index"), _cases())
def test_to_moves_every_tensor_and_casts_floating_point_only(
    info: ModuleInfo, index: int, device: torch.device
) -> None:
    module = _module_input(info, index, torch.device("cpu")).constructor()
    dtypes = {name: tensor.dtype for name, tensor in _tensors(module)}

    module.to(device).to(torch.float64)

    for name, tensor in _tensors(module):
        assert tensor.device.type == device.type, name
        expected = torch.float64 if dtypes[name].is_floating_point else dtypes[name]
        assert tensor.dtype == expected, name
    assert shared_storages(module) == []


class _Affine(nn.Module):
    """A module that follows every rule."""

    weight: torch.Tensor
    offset: torch.Tensor
    empty: torch.Tensor
    also_empty: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(3))
        self.register_buffer("offset", torch.zeros(3))
        self.register_buffer("empty", torch.zeros(0))
        self.register_buffer("also_empty", torch.zeros(2, 0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x + self.offset


class _Owner(nn.Module):
    """An owner whose submodule follows every rule."""

    def __init__(self) -> None:
        super().__init__()
        self.affine = _Affine()


class _OwnerRegisteringTheBufferOfItsSubmodule(nn.Module):
    """Breaks the single-registration rule, as Optora's issue #18 did."""

    offset: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.affine = _Affine()
        self.register_buffer("offset", self.affine.offset)


class _ViewNextToItsBase(nn.Module):
    """Breaks the single-registration rule with a view of a buffer."""

    base: torch.Tensor
    head: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("base", torch.zeros(4))
        self.register_buffer("head", self.base[:2])


class _Unannotated(nn.Module):
    """Breaks the annotation rule."""

    weight: int

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("scale", torch.ones(1))
        self.weight = nn.Parameter(torch.ones(1))  # type: ignore[assignment]


class _CountsCalls(nn.Module):
    """Writes a buffer in place, with no change of its values on the first call."""

    calls: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("calls", torch.zeros(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls.add_(0.0)
        return x


class _ReplacesBuffer(nn.Module):
    """Replaces a buffer by a new tensor."""

    last: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("last", torch.zeros(3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.last = x.detach()
        return x


class _CachesWarmStart(nn.Module):
    """Stores a plain attribute, as Optora's `DualAmbiguitySet` does."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.warm_start = x
        return x


class _AddsSubmodule(nn.Module):
    """Registers a submodule while it runs."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.child = nn.Identity()
        return x


def test_storage_check_accepts_separate_and_empty_tensors() -> None:
    assert shared_storages(_Affine()) == []
    assert shared_storages(_Owner()) == []


@pytest.mark.parametrize(
    ("module", "pair"),
    [
        (_OwnerRegisteringTheBufferOfItsSubmodule(), ("affine.offset", "offset")),
        (_ViewNextToItsBase(), ("base", "head")),
    ],
    ids=["registered-twice", "view-of-a-buffer"],
)
def test_storage_check_finds_tensors_registered_twice(
    module: nn.Module, pair: tuple[str, str]
) -> None:
    assert shared_storages(module) == [pair]


def test_annotation_check_accepts_annotated_tensors_and_skips_torch_modules() -> None:
    owner = _Owner()
    owner.linear = nn.Linear(2, 2)

    assert unannotated_tensors(owner) == []


def test_annotation_check_finds_tensors_without_a_tensor_annotation() -> None:
    assert sorted(unannotated_tensors(_Unannotated())) == ["scale", "weight"]


def test_state_check_accepts_a_forward_that_only_reads() -> None:
    assert state_changes(_Owner().affine, (torch.ones(3),)) == []


@pytest.mark.parametrize(
    ("module", "change"),
    [
        (_CountsCalls(), "tensor calls"),
        (_ReplacesBuffer(), "tensor last"),
        (_CachesWarmStart(), "attribute .warm_start"),
        (_AddsSubmodule(), "module child"),
    ],
    ids=["in-place-write", "replaced-buffer", "cached-attribute", "new-submodule"],
)
def test_state_check_finds_every_kind_of_write(module: nn.Module, change: str) -> None:
    assert change in state_changes(module, (torch.ones(3),))
