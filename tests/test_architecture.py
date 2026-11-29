"""Tests that keep the repository layout in line with the blueprint.

The rules are stated in `CONTRIBUTING.md`. Checking them here means a
layout drift fails the test suite instead of waiting for a reviewer.
"""

import subprocess
import sys
from pathlib import Path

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
