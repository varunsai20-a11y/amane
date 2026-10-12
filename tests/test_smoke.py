"""Smoke test for Amane foundation package."""

import amane


def test_package_import():
    """Verify that the amane package can be imported and exposes a version."""
    assert amane.__version__ is not None
    assert amane.__version__ == "0.1.0"
