"""Integration tests: the cmenpy dependency is importable and usable."""

from __future__ import annotations

import cmenpy as cm


def test_cmenpy_is_importable_and_versioned() -> None:
    assert isinstance(cm.__version__, str)


def test_bounds_exposes_search_space_shape() -> None:
    bounds = cm.Bounds([(-1.0, 1.0), (0.0, 2.0), (-3.0, 3.0)])  # ty: ignore[invalid-argument-type]

    assert bounds.ndim == 3
    assert len(bounds) == 3
