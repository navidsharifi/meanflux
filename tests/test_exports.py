"""Tests for the public namespace of the package."""

import meanflux


def test_every_exported_name_resolves() -> None:
    missing = [name for name in meanflux.__all__ if not hasattr(meanflux, name)]
    assert not missing


def test_exports_are_sorted_and_unique() -> None:
    assert list(meanflux.__all__) == sorted(set(meanflux.__all__), key=str.lower)
