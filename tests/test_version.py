"""Tests for the package version."""

import re
from importlib.metadata import version

import meanflux


def test_version_is_a_release_string() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", meanflux.__version__)


def test_version_matches_installed_metadata() -> None:
    assert version("meanflux") == meanflux.__version__
