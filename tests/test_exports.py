"""Tests for the public namespaces of the package and its subpackages."""

import importlib
import pkgutil
from types import ModuleType

import pytest

import meanflux

SUBPACKAGES = [
    module.name
    for module in pkgutil.walk_packages(meanflux.__path__, prefix="meanflux.")
    if module.ispkg
]


def _namespaces() -> list[ModuleType]:
    return [meanflux, *(importlib.import_module(name) for name in SUBPACKAGES)]


@pytest.mark.parametrize("namespace", _namespaces(), ids=lambda module: module.__name__)
def test_every_exported_name_resolves(namespace: ModuleType) -> None:
    missing = [name for name in namespace.__all__ if not hasattr(namespace, name)]
    assert not missing


@pytest.mark.parametrize("namespace", _namespaces(), ids=lambda module: module.__name__)
def test_exports_are_sorted_and_unique(namespace: ModuleType) -> None:
    assert list(namespace.__all__) == sorted(set(namespace.__all__), key=str.lower)
