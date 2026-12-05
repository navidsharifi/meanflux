"""Tests for the public namespaces of the package and its subpackages."""

import importlib
import inspect
import pkgutil
from types import ModuleType

import pytest

import meanflux

SUBPACKAGES = [
    module.name
    for module in pkgutil.walk_packages(meanflux.__path__, prefix="meanflux.")
    if module.ispkg
]

# Classes that a subpackage exports and the root deliberately does not.
# Diagnostics that results carry, read through a result rather than built by
# users, stay in their subpackage, as Optora keeps its convergence records.
NOT_REEXPORTED: frozenset[str] = frozenset({"ConvergenceStatus"})


def _namespaces() -> list[ModuleType]:
    return [meanflux, *(importlib.import_module(name) for name in SUBPACKAGES)]


@pytest.mark.parametrize("namespace", _namespaces(), ids=lambda module: module.__name__)
def test_every_exported_name_resolves(namespace: ModuleType) -> None:
    missing = [name for name in namespace.__all__ if not hasattr(namespace, name)]
    assert not missing


@pytest.mark.parametrize("namespace", _namespaces(), ids=lambda module: module.__name__)
def test_exports_are_sorted_and_unique(namespace: ModuleType) -> None:
    # Plain `sorted` order, as in Optora: classes, then dunders, then
    # functions and subpackages.
    assert list(namespace.__all__) == sorted(set(namespace.__all__))


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_root_reexports_the_classes_of_every_subpackage(name: str) -> None:
    subpackage = importlib.import_module(name)
    classes = {
        export
        for export in subpackage.__all__
        if inspect.isclass(getattr(subpackage, export))
    }

    assert classes - NOT_REEXPORTED <= set(meanflux.__all__)
    for export in classes & set(meanflux.__all__):
        assert getattr(meanflux, export) is getattr(subpackage, export)


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_root_exposes_every_subpackage_as_an_attribute(name: str) -> None:
    short_name = name.removeprefix("meanflux.")

    assert short_name in meanflux.__all__
    assert getattr(meanflux, short_name) is importlib.import_module(name)


def test_root_holds_no_workflow_function() -> None:
    functions = [
        name for name in meanflux.__all__ if inspect.isfunction(getattr(meanflux, name))
    ]
    assert not functions
