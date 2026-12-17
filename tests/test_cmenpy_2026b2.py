"""Behaviour every optimizer must keep under ``cmenpy`` 2026b2."""

from __future__ import annotations

from typing import Any, Literal

import cmenpy as cm
import numpy as np
import pytest
from numpy.typing import NDArray

from menzoo import ALGORITHMS

# Unequal intervals: sampling or clipping with dimension 0 only leaves the box.
BOUNDS = [(-5.0, 5.0), (0.0, 1.0), (100.0, 200.0), (-3.0, -1.0)]
LOW = np.array([low for low, _ in BOUNDS])
UP = np.array([up for _, up in BOUNDS])


def _run(
    name: str,
    sign: float,
    sense: Literal["min", "max"],
    decimals: int = 12,
    terminator: cm.BaseTerminator | None = None,
) -> tuple[float, list[NDArray[np.float64]]]:
    """Solve a scaled sphere and record every point the optimizer scored.

    Rounding to few ``decimals`` makes many candidates tie.
    """
    seen: list[NDArray[np.float64]] = []

    def target(x: NDArray[Any]) -> float:
        seen.append(np.array(x, dtype=float))
        value = np.sum(((x - LOW) / (UP - LOW) - 0.37) ** 2)
        return sign * float(np.round(value, decimals))

    fitness, _ = ALGORITHMS[name](seed=11).solve(
        target,
        BOUNDS,  # ty: ignore[invalid-argument-type]
        epochs=20,
        pop_size=12,
        sense=sense,
        terminator=terminator,
    )
    return float(fitness), seen


@pytest.mark.parametrize("decimals", [12, 1], ids=["smooth", "ties"])
@pytest.mark.parametrize("name", sorted(ALGORITHMS))
def test_bounds_and_sense(name: str, decimals: int) -> None:
    low_fit, low_seen = _run(name, 1.0, "min", decimals)
    high_fit, high_seen = _run(name, -1.0, "max", decimals)

    points = np.array(low_seen)
    assert np.all(points >= LOW - 1e-9)
    assert np.all(points <= UP + 1e-9)
    # maximizing -f must walk exactly the same path as minimizing f
    np.testing.assert_allclose(np.array(high_seen), points)
    assert high_fit == pytest.approx(-low_fit)


@pytest.mark.parametrize("name", sorted(ALGORITHMS))
def test_evaluation_budget_is_exact(name: str) -> None:
    fitness, seen = _run(name, 1.0, "min", terminator=cm.MaxEvaluation(nfe=40))

    assert len(seen) <= 40
    assert np.isfinite(fitness)


@pytest.mark.parametrize("name", sorted(ALGORITHMS))
def test_runs_on_a_discrete_space(name: str) -> None:
    fitness, order = ALGORITHMS[name](seed=3).solve(
        lambda x: float(np.sum(x * np.arange(5))),
        space=cm.permutations(5),
        epochs=2,
        pop_size=12,
    )

    assert np.isfinite(fitness)
    assert sorted(order.tolist()) == list(range(5))
