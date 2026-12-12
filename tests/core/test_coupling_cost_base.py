r"""Tests for `meanflux.core.coupling_cost_base`.

A local congestion cost $f(x, m) = \lambda m(x)$, defined here, exercises
what the base class does for every subclass: the checks of the density,
the working dtype, the result dtype and the registration of coefficients.
"""

import pytest
import torch
from torch import nn

from meanflux import CouplingCost, Grid

GRID = Grid(lower=-1.0, upper=1.0, size=5)


class Congestion(CouplingCost):
    r"""Local congestion $f(x, m) = \lambda m(x)$, constant on each cell."""

    weight: torch.Tensor

    def __init__(
        self,
        weight: torch.Tensor | float,
        *,
        validate: bool = False,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self._register_coefficient("weight", weight, device=None, dtype=dtype)
        self._check_coefficients(nonnegative=("weight",), validate=validate)

    def _cell_cost(
        self, points: torch.Tensor, density: torch.Tensor, spacing: float
    ) -> torch.Tensor:
        return self._node("weight") * density + 0.0 * points


def test_coupling_cost_is_abstract() -> None:
    with pytest.raises(TypeError, match="abstract"):
        CouplingCost()  # type: ignore[abstract]


def test_forward_evaluates_the_subclass_formula_on_the_cells(
    device: torch.device, dtype: torch.dtype
) -> None:
    weight = torch.tensor([1.0, 3.0], dtype=dtype, device=device)
    density = torch.rand(4, 2, GRID.size, dtype=dtype, device=device)

    cost = Congestion(weight)(density, grid=GRID)

    assert cost.dtype == dtype
    assert cost.device == density.device
    torch.testing.assert_close(cost, weight[:, None] * density)


def test_coefficients_broadcast_against_the_batch_of_the_density() -> None:
    weight = torch.ones(3, 1, 2, dtype=torch.float64)
    density = torch.rand(4, 2, GRID.size, dtype=torch.float64)

    assert Congestion(weight)(density, grid=GRID).shape == (3, 4, 2, GRID.size)


def test_result_promotes_the_dtypes_of_density_and_coefficients() -> None:
    cost = Congestion(torch.tensor(2.0, dtype=torch.float64))(
        torch.ones(1, GRID.size, dtype=torch.float32), grid=GRID
    )

    assert cost.dtype == torch.float64


def test_half_precision_computes_in_float32(half_dtype: torch.dtype) -> None:
    seen: list[torch.dtype] = []

    class Recording(Congestion):
        def _cell_cost(
            self, points: torch.Tensor, density: torch.Tensor, spacing: float
        ) -> torch.Tensor:
            seen.extend([points.dtype, density.dtype])
            return super()._cell_cost(points, density, spacing)

    cost = Recording(1.0, dtype=half_dtype)(
        torch.ones(1, GRID.size, dtype=half_dtype), grid=GRID
    )

    assert seen == [torch.float32, torch.float32]
    assert cost.dtype == half_dtype


def test_parameters_receive_gradients() -> None:
    weight = nn.Parameter(torch.tensor([2.0], dtype=torch.float64))
    density = torch.rand(1, GRID.size, dtype=torch.float64)

    Congestion(weight)(density, grid=GRID).sum().backward()

    assert weight.grad is not None
    torch.testing.assert_close(weight.grad, density.sum(-1))


@pytest.mark.parametrize(
    "shape", [(GRID.size,), (1, GRID.size - 1), (1, GRID.size + 1)], ids=str
)
def test_forward_rejects_a_density_off_the_grid(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="Expected density of shape"):
        Congestion(1.0)(torch.ones(shape), grid=GRID)


@pytest.mark.gpu
def test_forward_rejects_a_density_on_another_device() -> None:
    with pytest.raises(ValueError, match="Expected density on"):
        Congestion(1.0)(torch.ones(1, GRID.size, device="cuda"), grid=GRID)


def test_coefficient_checks_read_values_only_when_asked() -> None:
    Congestion(torch.tensor(-1.0))

    with pytest.raises(ValueError, match="weight to be finite and nonnegative"):
        Congestion(torch.tensor(-1.0), validate=True)
