"""Tests that keep the repository layout in line with the blueprint.

The rules are stated in `CONTRIBUTING.md`. Checking them here means a
layout drift fails the test suite instead of waiting for a reviewer.
"""

import importlib
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import meanflux

PACKAGE = Path(meanflux.__file__).parent
TESTS = Path(__file__).parent

# meanflux/<area>/<module>.py is the deepest allowed path, with one exception.
MAX_PARTS = 2
DEEPER_AREAS = {("solvers", "neural")}

# Imported lazily at the call site, or never imported by the package at all.
OPTIONAL_MODULES = ("optora", "scipy", "matplotlib", "hypothesis", "pytest")


def _public_modules() -> list[Path]:
    """Return the non-private modules of the package, relative to its root."""
    return sorted(
        path.relative_to(PACKAGE)
        for path in PACKAGE.rglob("*.py")
        if not path.name.startswith("_")
    )


def _import(module: Path) -> ModuleType:
    """Import a module of the package from its path relative to the root."""
    return importlib.import_module(
        ".".join(("meanflux", *module.with_suffix("").parts))
    )


def _defined_public_names(module: ModuleType) -> set[str]:
    """Return the names a module defines itself that have no underscore.

    Imported modules, classes and functions are skipped. A plain value such
    as a constant has no `__module__` and counts as defined here.
    """
    return {
        name
        for name, value in vars(module).items()
        if not name.startswith("_")
        and not isinstance(value, ModuleType)
        and getattr(value, "__module__", module.__name__) == module.__name__
    }


def test_module_and_package_names_are_lowercase_snake_case() -> None:
    pattern = re.compile(r"_?[a-z][a-z0-9]*(_[a-z0-9]+)*")
    invalid = [
        path.relative_to(PACKAGE).as_posix()
        for path in PACKAGE.rglob("*.py")
        for part in path.relative_to(PACKAGE).with_suffix("").parts
        if part != "__init__" and not pattern.fullmatch(part)
    ]
    assert not invalid


def test_modules_avoid_catch_all_names() -> None:
    banned = {"utils", "util", "helpers", "helper", "misc", "common", "tools"}
    offenders = [
        module.as_posix()
        for module in _public_modules()
        if banned & set(module.with_suffix("").parts)
    ]
    assert not offenders


def test_every_public_name_of_a_module_is_listed_in_its_all() -> None:
    unlisted = {
        module.as_posix(): sorted(names)
        for module in _public_modules()
        if (
            names := _defined_public_names(_import(module))
            - set(_import(module).__all__)
        )
    }
    assert not unlisted


def test_subpackages_export_the_public_names_of_their_modules() -> None:
    missing = {
        module.as_posix(): sorted(names)
        for module in _public_modules()
        if len(module.parts) > 1
        and (
            names := set(_import(module).__all__) - set(_import(module.parent).__all__)
        )
    }
    assert not missing


def test_modules_stay_within_the_depth_limit() -> None:
    too_deep = [
        module.as_posix()
        for module in _public_modules()
        if len(module.parts) > MAX_PARTS and module.parts[:-1] not in DEEPER_AREAS
    ]
    assert not too_deep


def test_every_public_module_has_a_mirrored_test_file() -> None:
    missing = [
        module.as_posix()
        for module in _public_modules()
        if not TESTS.joinpath(*module.parts[:-1], f"test_{module.name}").is_file()
    ]
    assert not missing


def test_every_subpackage_has_an_init_file() -> None:
    folders = {module.parent for module in _public_modules()}
    missing = [
        folder.as_posix()
        for folder in folders
        if not (PACKAGE / folder / "__init__.py").is_file()
    ]
    assert not missing


def test_typing_marker_is_shipped() -> None:
    assert (PACKAGE / "py.typed").is_file()


def test_import_loads_no_optional_dependency() -> None:
    script = (
        "import sys, meanflux; "
        f"print(sorted(set({OPTIONAL_MODULES!r}) & set(sys.modules)))"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"
