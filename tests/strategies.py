"""Hypothesis strategies of finite-horizon games, and replay of named ones.

The strategies draw small games, from both Hamiltonians, without a
coupling or with a mean-target or a local one, whose solves take a fraction
of a second. `network_instances` puts such games on a random tree of up to
four nodes, with labels in any order. `replay` adds the
named instances of `tests/instances.py` as explicit examples, so a property
is checked on every known hard regime on every run (lesson L30).
"""

from collections.abc import Callable, Iterable
from typing import TypeVar

from hypothesis import example, settings
from hypothesis import strategies as st

from tests.instances import (
    CouplingKind,
    HamiltonianKind,
    Instance,
    NetworkInstance,
    relabelled_supplier,
)

__all__ = [
    "EXAMPLES",
    "batches",
    "instances",
    "network_batches",
    "network_instances",
    "replay",
    "suppliers",
]

# Each example solves a game, so the properties draw a tenth of the examples
# of the active profile (10 by default, 200 with `thorough`).
EXAMPLES = max(1, settings().max_examples // 10)

_TestT = TypeVar("_TestT", bound=Callable[..., None])


def replay(
    name: str, values: Iterable[object], **fixed: object
) -> Callable[[_TestT], _TestT]:
    """Add one explicit Hypothesis example per value of the argument `name`."""

    def decorate(test: _TestT) -> _TestT:
        for value in values:
            test = example(**{name: value}, **fixed)(test)
        return test

    return decorate


_POSITIVE = st.floats(0.1, 2.0)


def _couplings(
    kind: CouplingKind | None, *, monotone: bool = False
) -> st.SearchStrategy[tuple[float, float] | float | None]:
    r"""Return the strategy of the coupling of an instance of one kind.

    A monotone mean-target coupling has $\kappa \theta \le 0$, so its weight
    $\theta$ is drawn from $[-2, 0]$ instead of $[-2, 1]$.
    """
    if kind == "mean_target":
        weights = st.floats(-2.0, 0.0 if monotone else 1.0)
        return st.tuples(st.floats(0.0, 3.0), weights)
    if kind == "local":
        return st.floats(0.0, 3.0)
    return st.none()


@st.composite
def instances(
    draw: st.DrawFn,
    like: Instance | None = None,
    hamiltonian: HamiltonianKind | None = None,
    *,
    monotone: bool = False,
) -> Instance:
    """Draw a small game.

    Args:
        draw: Hypothesis draw function.
        like: Instance whose batch key the drawn game takes, if given.
        hamiltonian: Kind of Hamiltonian, drawn if not given.
        monotone: Draw only couplings that are monotone in the sense of
            Lasry and Lions, for which the equilibrium is unique.
    """
    kinds: tuple[HamiltonianKind, ...] = ("linear_quadratic", "order_rate")
    kind = draw(st.sampled_from(kinds)) if hamiltonian is None else hamiltonian
    size = draw(st.integers(11, 31))
    horizon = draw(st.floats(0.1, 1.0))
    steps = draw(st.integers(2, 4))
    couplings: tuple[CouplingKind | None, ...] = (None, "mean_target", "local")
    coupling = draw(st.sampled_from(couplings))
    if like is not None:
        kind, size, horizon, steps, coupling = (
            like.hamiltonian,
            like.size,
            like.horizon,
            like.steps,
            like.coupling_kind,
        )
    last = st.floats(-2.0, 4.0) if kind == "linear_quadratic" else st.floats(0.5, 5.0)
    return Instance(
        name="drawn",
        hamiltonian=kind,
        costs=(draw(st.floats(0.5, 2.0)), draw(_POSITIVE), draw(last)),
        demand=draw(st.floats(0.0, 1.5)),
        volatility=draw(st.floats(0.1, 1.0)),
        initial_mean=draw(st.floats(-3.0, 6.0)),
        initial_variance=draw(st.just(0.0) | st.floats(0.05, 1.0)),
        coupling=draw(_couplings(coupling, monotone=monotone)),
        horizon=horizon,
        steps=steps,
        size=size,
    )


@st.composite
def batches(draw: st.DrawFn) -> tuple[Instance, ...]:
    """Draw two or three games that can be solved as one batch."""
    first = draw(instances())
    others = [draw(instances(like=first)) for _ in range(draw(st.integers(1, 2)))]
    return (first, *others)


@st.composite
def suppliers(draw: st.DrawFn, *, max_nodes: int = 4) -> tuple[int | None, ...]:
    """Draw a tree by the supplier of every node, with labels in any order.

    Node `k` of the drawn tree takes its supplier among the nodes before
    it, which gives every tree shape from a serial chain to a distribution
    network, and a permutation then renames the nodes.
    """
    count = draw(st.integers(1, max_nodes))
    supplier = [None, *(draw(st.integers(0, node - 1)) for node in range(1, count))]
    return relabelled_supplier(supplier, draw(st.permutations(range(count))))


@st.composite
def network_instances(
    draw: st.DrawFn, like: NetworkInstance | None = None
) -> NetworkInstance:
    r"""Draw a small game on a supply network.

    Rationing is drawn for the order-rate game only. Firms of the
    linear-quadratic game may return goods, so the demand of their supplier
    can be negative, and with rationing its fill factor $\varphi$ can be
    small at the same time. The numerical Hamiltonian then loses about
    $2.5 \, \epsilon \, D^2 c / (2 \varphi^2)$ to cancellation, measured
    against rational arithmetic, $10^{-8}$ at $\varphi = 2 \cdot 10^{-4}$,
    which is no longer rounding. Without rationing the fill factor stays
    at the drawn one, at least one half.

    Args:
        draw: Hypothesis draw function.
        like: Instance whose network key the drawn game takes, if given, so
            that both can be solved as one batch.
    """
    supplier = draw(suppliers()) if like is None else like.supplier
    first = draw(instances(like=None if like is None else like.nodes[0]))
    others = [draw(instances(like=first)) for _ in supplier[1:]]
    if like is not None:
        rationing = like.rationing
    else:
        rationing = first.hamiltonian == "order_rate" and draw(st.booleans())
    return NetworkInstance(
        name="drawn",
        supplier=supplier,
        nodes=(first, *others),
        population_weight=tuple(draw(st.floats(0.25, 2.0)) for _ in supplier),
        rationing=rationing,
        fill_factor=draw(st.floats(0.5, 1.0)),
    )


@st.composite
def network_batches(draw: st.DrawFn) -> tuple[NetworkInstance, ...]:
    """Draw two to four networks that can be solved as one batch."""
    first = draw(network_instances())
    count = draw(st.integers(1, 3))
    return (first, *(draw(network_instances(like=first)) for _ in range(count)))
