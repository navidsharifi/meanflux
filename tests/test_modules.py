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
- `forward` writes no buffer, parameter or attribute, neither of its own
  module nor of a module or tensor it is given (a solve leaves the
  problem as it was);
- `.to()` moves every tensor, and changes the dtype of floating-point
  tensors only, and `forward` then runs on the new device and dtype;
- the gradient of the output reaches every `nn.Parameter`, of the module
  and of the modules it is given.

Each check is also run on small modules that break its rule, so that a
check which can never fail is caught.
"""

import importlib
import inspect
import pkgutil
import types
import typing
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields, is_dataclass

import pytest
import torch
from torch import nn

import meanflux
from meanflux import (
    ContinuationSolver,
    ErgodicProblem,
    ErgodicSolver,
    FiniteHorizonProblem,
    FixedPointSolver,
    GaussSeidelSolver,
    Grid,
    LinearQuadraticHamiltonian,
    LocalCouplingCost,
    MeanTargetCouplingCost,
    NewtonSolver,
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


def module_inputs_local_coupling_cost(device: torch.device) -> list[ModuleInput]:
    grid = Grid(lower=-2.0, upper=2.0, size=9)
    density = torch.linspace(0.0, 2.0, 9, device=device).expand(3, 9) / 4.5
    return [
        ModuleInput(
            lambda: LocalCouplingCost(2.0, device=device),
            forward_input=(density,),
            forward_kwargs={"grid": grid},
            desc="scalar",
        ),
        ModuleInput(
            lambda: LocalCouplingCost(nn.Parameter(torch.ones(3, device=device))),
            forward_input=(density,),
            forward_kwargs={"grid": grid},
            desc="parameter",
        ),
    ]


def module_inputs_mean_target_coupling_cost(
    device: torch.device,
) -> list[ModuleInput]:
    grid = Grid(lower=-2.0, upper=2.0, size=9)
    # Mass 1 with mean 5/6, so that the mean weight has an effect.
    density = torch.linspace(0.0, 2.0, 9, device=device).expand(3, 9) / 4.5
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


def module_inputs_ergodic_problem(device: torch.device) -> list[ModuleInput]:
    grid = Grid(lower=-2.0, upper=2.0, size=9)
    return [
        ModuleInput(
            lambda: ErgodicProblem(
                hamiltonian=OrderRateHamiltonian(1.0, 0.1, 1.0, device=device),
                grid=grid,
                demand=2.0,
                volatility=0.5,
            ),
            desc="numbers",
        ),
        ModuleInput(
            lambda: ErgodicProblem(
                hamiltonian=OrderRateHamiltonian(
                    *(parameter(value, device) for value in (1.0, 0.1, 1.0))
                ),
                grid=grid,
                demand=parameter(2.0, device),
                volatility=parameter(0.5, device),
                coupling_cost=LocalCouplingCost(parameter(1.0, device)),
                fill_factor=parameter(0.8, device),
                density_guess=density_guess(1, device=device),
            ),
            desc="every-coefficient-a-parameter",
        ),
        ModuleInput(
            lambda: ErgodicProblem(
                hamiltonian=OrderRateHamiltonian(1.0, 0.1, 1.0, device=device),
                grid=grid,
                demand=torch.full((3,), 0.5, device=device),
                volatility=0.5,
                fill_factor=torch.full((3,), 0.8, device=device),
                network=SupplyNetwork([None, 0, 0], device=device),
                population_weight=torch.full((3,), 0.5, device=device),
            ),
            desc="network",
        ),
        ModuleInput(
            lambda: ErgodicProblem(
                hamiltonian=OrderRateHamiltonian(
                    *(nodes(value, device) for value in (1.0, 0.1, 1.0))
                ),
                grid=grid,
                demand=nodes(0.5, device),
                volatility=nodes(0.5, device),
                coupling_cost=LocalCouplingCost(nodes(1.0, device)),
                fill_factor=nodes(0.9, device),
                network=SupplyNetwork([None, 0, 0], device=device),
                population_weight=nodes(0.5, device),
                density_guess=density_guess(3, device=device),
            ),
            desc="network-parameters",
        ),
        ModuleInput(
            lambda: ErgodicProblem(
                hamiltonian=OrderRateHamiltonian(1.0, 0.1, 1.0, device=device),
                grid=grid,
                demand=2.0,
                volatility=0.5,
                coupling_cost=LocalCouplingCost(1.0, device=device),
                density_guess=density_guess(1, device=device).detach(),
            ),
            desc="guess",
        ),
        ModuleInput(
            lambda: ErgodicProblem(
                hamiltonian=OrderRateHamiltonian(1.0, 0.1, 1.0, device=device),
                grid=grid,
                demand=torch.full((3,), 0.5, device=device),
                volatility=0.5,
                coupling_cost=LocalCouplingCost(1.0, device=device),
                network=SupplyNetwork([None, 0, 0], device=device),
                density_guess=density_guess(3, device=device).detach(),
            ),
            desc="network-guess",
        ),
        ModuleInput(
            lambda: ErgodicProblem(
                hamiltonian=OrderRateHamiltonian(
                    *(points(value, device) for value in (1.0, 0.1, 1.0))
                ),
                grid=grid,
                demand=points(2.0, device),
                volatility=points(0.5, device),
                coupling_cost=LocalCouplingCost(points(1.0, device)),
                fill_factor=points(0.8, device),
                density_guess=density_guess(2, 1, device=device),
            ),
            desc="sequence-parameters",
        ),
    ]


def module_inputs_ergodic_solver(device: torch.device) -> list[ModuleInput]:
    problems = module_inputs_ergodic_problem(device)
    return [
        ModuleInput(
            lambda: ErgodicSolver(max_iter=2),
            forward_input=(problems[0].constructor(),),
            desc="numbers",
        ),
        ModuleInput(
            lambda: ErgodicSolver(max_iter=2),
            forward_input=(problems[1].constructor(),),
            desc="every-coefficient-a-parameter",
        ),
        ModuleInput(
            lambda: ErgodicSolver(max_iter=2),
            forward_input=(problems[4].constructor(),),
            desc="guess",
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
                demand=nn.Parameter(torch.full((2, 1, 1), 2.0, device=device)),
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
        ModuleInput(
            lambda: build(
                LinearQuadraticHamiltonian(
                    *(parameter(value, device) for value in (1.0, 0.5, 0.5))
                ),
                demand=path(2.0, device),
                volatility=parameter(0.5, device),
                fill_factor=path(0.8, device),
                population_weight=0.5,
                terminal_cost=nn.Parameter(
                    torch.linspace(0.0, 1.0, 9, device=device).unsqueeze(0)
                ),
                coupling_cost=MeanTargetCouplingCost(
                    parameter(1.0, device), parameter(0.5, device)
                ),
                density_guess=density_guess(1, 5, device=device),
            ),
            desc="every-coefficient-a-parameter",
        ),
        ModuleInput(
            lambda: build(
                OrderRateHamiltonian(
                    *(parameter(value, device) for value in (1.0, 0.1, 1.0))
                ),
                demand=path(2.0, device),
                volatility=parameter(0.5, device),
            ),
            desc="order-rate-parameters",
        ),
        ModuleInput(
            lambda: FiniteHorizonProblem(
                hamiltonian=OrderRateHamiltonian(1.0, 0.1, 1.0, device=device),
                grid=grid,
                time_grid=TimeGrid(horizon=1.0, steps=4),
                demand=torch.full((3, 5), 2.0, device=device),
                volatility=0.5,
                initial_density=density.expand(3, -1).clone(),
                fill_factor=torch.full((3, 1), 0.8, device=device),
                network=SupplyNetwork([None, 0, 0], device=device),
                population_weight=torch.full((3,), 0.5, device=device),
            ),
            desc="network",
        ),
        ModuleInput(
            lambda: FiniteHorizonProblem(
                hamiltonian=OrderRateHamiltonian(
                    *(nodes(value, device) for value in (1.0, 0.1, 1.0))
                ),
                grid=grid,
                time_grid=TimeGrid(horizon=1.0, steps=4),
                demand=nn.Parameter(torch.full((3, 5), 0.5, device=device)),
                volatility=nodes(0.5, device),
                initial_density=density.expand(3, -1).clone(),
                terminal_cost=nn.Parameter(
                    torch.linspace(0.0, 1.0, 9, device=device).expand(3, -1).clone()
                ),
                fill_factor=nn.Parameter(torch.full((3, 1), 0.9, device=device)),
                network=SupplyNetwork([None, 0, 0], device=device),
                population_weight=nodes(0.5, device),
                density_guess=density_guess(3, 5, device=device),
            ),
            desc="network-parameters",
        ),
        ModuleInput(
            lambda: build(
                LinearQuadraticHamiltonian(1.0, 0.5, 0.0, device=device),
                demand=2.0,
                volatility=0.5,
                coupling_cost=MeanTargetCouplingCost(1.0, 0.5, device=device),
                density_guess=density_guess(1, 5, device=device).detach(),
            ),
            desc="guess",
        ),
        ModuleInput(
            lambda: FiniteHorizonProblem(
                hamiltonian=LinearQuadraticHamiltonian(1.0, 0.5, 0.0, device=device),
                grid=grid,
                time_grid=TimeGrid(horizon=1.0, steps=4),
                demand=2.0,
                volatility=0.5,
                initial_density=density.expand(3, -1).clone(),
                coupling_cost=MeanTargetCouplingCost(1.0, 0.5, device=device),
                network=SupplyNetwork([None, 0, 0], device=device),
                density_guess=density_guess(3, 5, device=device).detach(),
            ),
            desc="network-guess",
        ),
        ModuleInput(
            lambda: build(
                LinearQuadraticHamiltonian(
                    *(points(value, device) for value in (1.0, 0.5, 0.5))
                ),
                demand=nn.Parameter(torch.full((2, 1, 1), 2.0, device=device)),
                volatility=points(0.5, device),
                fill_factor=nn.Parameter(torch.full((2, 1, 1), 0.8, device=device)),
                population_weight=0.5,
                terminal_cost=nn.Parameter(
                    torch.linspace(0.0, 1.0, 9, device=device).expand(2, 1, -1).clone()
                ),
                coupling_cost=MeanTargetCouplingCost(
                    points(1.0, device), points(0.5, device)
                ),
                density_guess=density_guess(2, 1, 5, device=device),
            ),
            desc="sequence-parameters",
        ),
    ]


def points(value: float, device: torch.device) -> nn.Parameter:
    """Return a coefficient of two scenarios of one node, shape `(2, 1)`.

    The two scenarios are the points of a `ContinuationSolver`.
    """
    return nn.Parameter(torch.full((2, 1), value, device=device))


def parameter(value: float, device: torch.device) -> nn.Parameter:
    """Return a coefficient of one node as a parameter of shape `(1,)`."""
    return nn.Parameter(torch.full((1,), value, device=device))


def nodes(value: float, device: torch.device) -> nn.Parameter:
    """Return a coefficient of three nodes as a parameter of shape `(3,)`."""
    return nn.Parameter(torch.full((3,), value, device=device))


def path(value: float, device: torch.device) -> nn.Parameter:
    """Return a constant path of one node as a parameter of shape `(1, 1)`."""
    return nn.Parameter(torch.full((1, 1), value, device=device))


def density_guess(*shape: int, device: torch.device) -> nn.Parameter:
    """Return a guess of the density as a parameter of shape `(*shape, 9)`.

    It has mass one on the grid of 9 points of the problems here, and it is
    not uniform, so it differs from the start of a solver without a guess.
    """
    density = torch.linspace(0.05, 0.45, 9, device=device)
    return nn.Parameter(density.expand(*shape, 9).clone())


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
        ModuleInput(
            # Two chunks of one scenario, each solved with swapped tensors.
            lambda: FixedPointSolver(relaxation=0.5, max_iter=1, chunk_size=1),
            forward_input=(problems[1].constructor(),),
            desc="chunks",
        ),
        ModuleInput(
            lambda: FixedPointSolver(relaxation=0.5, max_iter=2),
            forward_input=(problems[3].constructor(),),
            desc="every-coefficient-a-parameter",
        ),
        ModuleInput(
            lambda: FixedPointSolver(max_iter=2),
            forward_input=(problems[4].constructor(),),
            desc="order-rate-parameters",
        ),
        ModuleInput(
            lambda: FixedPointSolver(max_iter=2),
            forward_input=(problems[7].constructor(),),
            desc="guess",
        ),
    ]


def module_inputs_newton_solver(device: torch.device) -> list[ModuleInput]:
    problems = module_inputs_finite_horizon_problem(device)
    return [
        ModuleInput(
            lambda: NewtonSolver(max_iter=2),
            forward_input=(problems[2].constructor(),),
            desc="coupled",
        ),
        ModuleInput(
            lambda: NewtonSolver(max_iter=1, gmres_iterations=2),
            forward_input=(problems[1].constructor(),),
            desc="parameters",
        ),
        ModuleInput(
            # Two chunks of one scenario, each solved with swapped tensors.
            lambda: NewtonSolver(max_iter=1, gmres_iterations=2, chunk_size=1),
            forward_input=(problems[1].constructor(),),
            desc="chunks",
        ),
        ModuleInput(
            lambda: NewtonSolver(max_iter=2, gmres_iterations=2),
            forward_input=(problems[3].constructor(),),
            desc="every-coefficient-a-parameter",
        ),
        ModuleInput(
            lambda: NewtonSolver(max_iter=2),
            forward_input=(problems[4].constructor(),),
            desc="order-rate-parameters",
        ),
        ModuleInput(
            lambda: NewtonSolver(max_iter=2),
            forward_input=(problems[7].constructor(),),
            desc="guess",
        ),
    ]


def module_inputs_gauss_seidel_solver(device: torch.device) -> list[ModuleInput]:
    problems = module_inputs_finite_horizon_problem(device)
    ergodic_problems = module_inputs_ergodic_problem(device)
    return [
        ModuleInput(
            lambda: GaussSeidelSolver(FixedPointSolver(max_iter=2), max_iter=2),
            forward_input=(problems[5].constructor(),),
            desc="network",
        ),
        ModuleInput(
            lambda: GaussSeidelSolver(
                FixedPointSolver(relaxation=0.5, max_iter=2), max_iter=2
            ),
            forward_input=(problems[6].constructor(),),
            desc="every-coefficient-a-parameter",
        ),
        ModuleInput(
            lambda: GaussSeidelSolver(ErgodicSolver(max_iter=2), max_iter=2),
            forward_input=(ergodic_problems[2].constructor(),),
            desc="ergodic-network",
        ),
        ModuleInput(
            lambda: GaussSeidelSolver(ErgodicSolver(max_iter=2), max_iter=2),
            forward_input=(ergodic_problems[3].constructor(),),
            desc="ergodic-every-coefficient-a-parameter",
        ),
        ModuleInput(
            lambda: GaussSeidelSolver(NewtonSolver(max_iter=2), max_iter=2),
            forward_input=(problems[6].constructor(),),
            desc="newton-every-coefficient-a-parameter",
        ),
        ModuleInput(
            lambda: GaussSeidelSolver(FixedPointSolver(max_iter=2), max_iter=2),
            forward_input=(problems[8].constructor(),),
            desc="guess",
        ),
        ModuleInput(
            lambda: GaussSeidelSolver(ErgodicSolver(max_iter=2), max_iter=2),
            forward_input=(ergodic_problems[5].constructor(),),
            desc="ergodic-guess",
        ),
    ]


def module_inputs_continuation_solver(device: torch.device) -> list[ModuleInput]:
    problems = module_inputs_finite_horizon_problem(device)
    ergodic_problems = module_inputs_ergodic_problem(device)
    return [
        ModuleInput(
            lambda: ContinuationSolver(FixedPointSolver(relaxation=0.5, max_iter=2)),
            forward_input=(problems[9].constructor(),),
            desc="every-coefficient-a-parameter",
        ),
        ModuleInput(
            lambda: ContinuationSolver(
                NewtonSolver(max_iter=2, gmres_iterations=2), dim=-1, reverse=True
            ),
            forward_input=(problems[1].constructor(),),
            desc="reverse",
        ),
        ModuleInput(
            lambda: ContinuationSolver(ErgodicSolver(max_iter=2)),
            forward_input=(ergodic_problems[6].constructor(),),
            desc="ergodic-every-coefficient-a-parameter",
        ),
    ]


module_db: list[ModuleInfo] = [
    ModuleInfo(
        ContinuationSolver, module_inputs_func=module_inputs_continuation_solver
    ),
    ModuleInfo(ErgodicProblem, module_inputs_func=module_inputs_ergodic_problem),
    ModuleInfo(ErgodicSolver, module_inputs_func=module_inputs_ergodic_solver),
    ModuleInfo(
        FiniteHorizonProblem, module_inputs_func=module_inputs_finite_horizon_problem
    ),
    ModuleInfo(FixedPointSolver, module_inputs_func=module_inputs_fixed_point_solver),
    ModuleInfo(GaussSeidelSolver, module_inputs_func=module_inputs_gauss_seidel_solver),
    ModuleInfo(
        LinearQuadraticHamiltonian,
        module_inputs_func=module_inputs_linear_quadratic_hamiltonian,
    ),
    ModuleInfo(LocalCouplingCost, module_inputs_func=module_inputs_local_coupling_cost),
    ModuleInfo(
        MeanTargetCouplingCost,
        module_inputs_func=module_inputs_mean_target_coupling_cost,
    ),
    ModuleInfo(NewtonSolver, module_inputs_func=module_inputs_newton_solver),
    ModuleInfo(
        OrderRateHamiltonian, module_inputs_func=module_inputs_order_rate_hamiltonian
    ),
    ModuleInfo(SupplyNetwork, module_inputs_func=module_inputs_supply_network),
]


def _cases(
    predicate: Callable[[ModuleInput], bool] = lambda module_input: True,
) -> list[object]:
    """Return one pytest parameter per module input, named after the input.

    Args:
        predicate: Keeps the inputs, built on the CPU, for which it is true.
    """
    return [
        pytest.param(info, index, id=f"{info.module_cls.__name__}-{module_input.desc}")
        for info in module_db
        for index, module_input in enumerate(
            info.module_inputs_func(torch.device("cpu"))
        )
        if predicate(module_input)
    ]


def _computes(module_input: ModuleInput) -> bool:
    return module_input.forward_input is not None


def _arguments(module_input: ModuleInput) -> list[object]:
    """Return the positional and keyword arguments of `forward` in one list."""
    return [*(module_input.forward_input or ()), *module_input.forward_kwargs.values()]


def _parameters(
    module: nn.Module, arguments: list[object]
) -> list[tuple[str, nn.Parameter]]:
    """Return the parameters of the module and of every module argument."""
    modules = [("", module)] + [
        (f"input {index}.", value)
        for index, value in enumerate(arguments)
        if isinstance(value, nn.Module)
    ]
    return [
        (f"{prefix}{name}", value)
        for prefix, owner in modules
        for name, value in owner.named_parameters()
    ]


def _has_parameters(module_input: ModuleInput) -> bool:
    return _computes(module_input) and bool(
        _parameters(module_input.constructor(), _arguments(module_input))
    )


def output_tensors(output: object) -> list[torch.Tensor]:
    """Return the tensors of an output: a tensor, a sequence or a dataclass."""
    if isinstance(output, torch.Tensor):
        return [output]
    if isinstance(output, tuple | list):
        return [tensor for item in output for tensor in output_tensors(item)]
    if is_dataclass(output) and not isinstance(output, type):
        return [
            tensor
            for item in fields(output)
            for tensor in output_tensors(getattr(output, item.name))
        ]
    return []


def uneven_weights(tensor: torch.Tensor) -> torch.Tensor:
    """Return weights from 1 to 2 over the elements of a tensor, in order."""
    weights = torch.linspace(1.0, 2.0, tensor.numel(), dtype=tensor.dtype)
    return weights.to(tensor.device).reshape(tensor.shape)


def _moved(value: object, device: torch.device, dtype: torch.dtype) -> object:
    """Move a module or tensor argument, casting floating-point tensors only."""
    if isinstance(value, nn.Module):
        return value.to(device=device, dtype=dtype)
    if isinstance(value, torch.Tensor):
        return value.to(
            device=device, dtype=dtype if value.is_floating_point() else None
        )
    return value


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


def _is_tensor_hint(hint: object) -> bool:
    """Return whether a hint is a tensor class or an optional one.

    An optional tensor, `torch.Tensor | None`, is the hint of a buffer that
    may be registered as `None`, as `running_mean` of the batch
    normalisation of PyTorch.
    """
    members: tuple[object, ...] = (hint,)
    if typing.get_origin(hint) in (types.UnionType, typing.Union):
        members = typing.get_args(hint)
    tensors = [member for member in members if member is not type(None)]
    return (
        len(tensors) == 1
        and inspect.isclass(tensors[0])
        and issubclass(tensors[0], torch.Tensor)
    )


def unannotated_tensors(module: nn.Module) -> list[str]:
    """Return the parameters and buffers without a tensor annotation on their class.

    A buffer registered as `None` needs an optional tensor annotation. A
    submodule from PyTorch, such as `nn.Linear`, follows the conventions of
    PyTorch and is skipped.
    """
    missing: list[str] = []
    for prefix, submodule in module.named_modules():
        cls = type(submodule)
        if cls.__module__.startswith("torch."):
            continue
        hints = typing.get_type_hints(cls)
        tensors = submodule._parameters | submodule._buffers
        for name, tensor in tensors.items():
            hint = hints.get(name)
            optional = hint is not None and type(None) in typing.get_args(hint)
            if not _is_tensor_hint(hint) or (tensor is None and not optional):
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


def _input_state(arguments: list[object]) -> dict[str, tuple[int, int]]:
    """Record the state of every module and tensor argument of a call."""
    state = {}
    for index, value in enumerate(arguments):
        if isinstance(value, nn.Module):
            for key, entry in _state(value).items():
                state[f"input {index} {key}"] = entry
        elif isinstance(value, torch.Tensor):
            state[f"input {index}"] = (id(value), value._version)
    return state


def state_changes(
    module: nn.Module,
    forward_input: tuple[object, ...],
    forward_kwargs: Mapping[str, object] | None = None,
) -> list[str]:
    """Call the module and return what its call added, replaced or wrote.

    The check covers the module itself and every module or tensor it is
    given, so a solver that wrote into its problem, or a routine that wrote
    into an input in place, is caught.
    """
    kwargs = dict(forward_kwargs or {})
    arguments = [*forward_input, *kwargs.values()]
    before = {**_state(module), **_input_state(arguments)}
    module(*forward_input, **kwargs)
    after = {**_state(module), **_input_state(arguments)}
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


@pytest.mark.parametrize(("info", "index"), _cases(_computes))
def test_forward_runs_after_to_on_the_new_device_and_dtype(
    info: ModuleInfo, index: int, device: torch.device
) -> None:
    module_input = _module_input(info, index, torch.device("cpu"))
    module = module_input.constructor().to(device=device, dtype=torch.float64)
    forward_input = [
        _moved(value, device, torch.float64)
        for value in module_input.forward_input or ()
    ]
    forward_kwargs = {
        key: _moved(value, device, torch.float64)
        for key, value in module_input.forward_kwargs.items()
    }

    tensors = output_tensors(module(*forward_input, **forward_kwargs))

    assert tensors
    for tensor in tensors:
        assert tensor.device.type == device.type
        if tensor.is_floating_point():
            assert tensor.dtype == torch.float64


@pytest.mark.parametrize(("info", "index"), _cases(_has_parameters))
def test_gradient_reaches_every_parameter(
    info: ModuleInfo, index: int, device: torch.device
) -> None:
    module_input = _module_input(info, index, device)
    module = module_input.constructor()
    parameters = _parameters(module, _arguments(module_input))

    output = module(*(module_input.forward_input or ()), **module_input.forward_kwargs)
    # Uneven weights, so that no gradient cancels on the symmetric test grids.
    loss = sum(
        (tensor * uneven_weights(tensor)).sum()
        for tensor in output_tensors(output)
        if tensor.requires_grad
    )
    assert isinstance(loss, torch.Tensor)
    loss.backward()

    for name, value in parameters:
        assert value.grad is not None, f"no gradient reaches {name}"
        assert bool(torch.isfinite(value.grad).all()), name
        assert bool((value.grad != 0).any()), f"the gradient of {name} is zero"


class _Affine(nn.Module):
    """A module that follows every rule."""

    weight: torch.Tensor
    offset: torch.Tensor
    empty: torch.Tensor
    also_empty: torch.Tensor
    absent: torch.Tensor | None
    present: torch.Tensor | None

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(3))
        self.register_buffer("offset", torch.zeros(3))
        self.register_buffer("absent", None)
        self.register_buffer("present", torch.ones(1))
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
    count: int | None
    absent: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("scale", torch.ones(1))
        self.register_buffer("count", None)
        self.register_buffer("absent", None)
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


class _WritesItsInput(nn.Module):
    """Breaks the rule: it scales its input in place."""

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values.mul_(2.0)


class _WritesTheModuleItIsGiven(nn.Module):
    """Breaks the rule: it writes a buffer of the module it is given."""

    def forward(self, values: torch.Tensor, owner: nn.Module) -> torch.Tensor:
        assert isinstance(owner, _CountsCalls)
        owner.calls.add_(1)
        return values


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
    # `absent` is registered as `None` under a hint that is not optional.
    assert sorted(unannotated_tensors(_Unannotated())) == [
        "absent",
        "count",
        "scale",
        "weight",
    ]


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


def test_state_check_finds_writes_to_the_arguments() -> None:
    assert state_changes(_WritesItsInput(), (torch.ones(3),)) == ["input 0"]
    assert state_changes(
        _WritesTheModuleItIsGiven(), (torch.ones(3),), {"owner": _CountsCalls()}
    ) == ["input 1 tensor calls"]


def test_output_tensors_are_collected_from_sequences_and_dataclasses() -> None:
    first, second = torch.zeros(1), torch.ones(2)

    @dataclass(frozen=True)
    class _Record:
        value: torch.Tensor
        pair: tuple[torch.Tensor, int]

    collected = output_tensors(_Record(first, (second, 3)))

    assert [
        tensor is item for tensor, item in zip(collected, (first, second), strict=True)
    ] == [
        True,
        True,
    ]
    assert output_tensors("text") == []
