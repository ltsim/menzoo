"""Smoke tests: every registered optimizer runs on an opfunu benchmark."""

from __future__ import annotations

from typing import Any

import cmenpy as cm
import numpy as np
import opfunu
import pytest
from numpy.typing import NDArray

from menzoo import (
    ALGORITHMS,
    GROUPS,
    OptimizerInfo,
    describe_optimizer,
    find_optimizers,
    get_optimizer,
    prepare,
)

BOUNDS = cm.Bounds([(-5.0, 5.0)] * 3)  # ty: ignore[invalid-argument-type]

_QUARTIC = opfunu.get_functions_by_classname("Quartic")[0](ndim=3)


def quartic(x: NDArray[Any]) -> float:
    """Quartic benchmark from ``opfunu-core``, in the ``cmenpy`` target contract."""
    return float(_QUARTIC.evaluate(x))


@pytest.mark.parametrize("name", sorted(ALGORITHMS))
def test_optimizer_runs(name: str) -> None:
    model = ALGORITHMS[name](seed=7)
    fitness, position = model.solve(quartic, BOUNDS, epochs=4, pop_size=8)

    assert isinstance(fitness, float)
    assert np.isfinite(fitness)
    assert isinstance(position, np.ndarray)
    assert position.shape == (3,)
    assert np.all(position >= -5.0)
    assert np.all(position <= 5.0)


def test_registry_uses_full_names_only() -> None:
    assert ALGORITHMS["GreyWolfOptimizer"] is get_optimizer("GreyWolfOptimizer")
    assert "OriginalGWO" not in ALGORITHMS
    assert "GWO" not in ALGORITHMS
    assert sum(len(v) for v in GROUPS.values()) == 123
    assert len(ALGORITHMS) == 206


def test_mixin_operators_are_visible() -> None:
    model = ALGORITHMS["GreyWolfOptimizer"](seed=1)
    kernels = prepare(model)
    # inherited global + family-specific operators show up through the MRO
    assert "clip" in kernels
    assert "hunt" in kernels


def test_get_optimizer_case_and_suggestions() -> None:
    assert get_optimizer("GWO") is get_optimizer("GreyWolfOptimizer")
    assert get_optimizer("PSO") is get_optimizer("ParticleSwarmOptimization")
    assert get_optimizer("gwo", ignore_case=True) is get_optimizer("GreyWolfOptimizer")
    assert get_optimizer("greywolfoptimizer", ignore_case=True) is get_optimizer(
        "GreyWolfOptimizer"
    )
    assert describe_optimizer("GWO") == describe_optimizer("GreyWolfOptimizer")
    with pytest.raises(KeyError, match="GreyWolfOptimizer"):
        get_optimizer("GreyWolf")


def test_describe_optimizer() -> None:
    info = describe_optimizer("GreyWolfOptimizer")
    assert isinstance(info, OptimizerInfo)
    assert info.taxonomy == "swarm"
    assert info.package == "gwo"
    assert info.acronym == "GWO"
    assert info.is_primary is True
    assert info.model is get_optimizer("GreyWolfOptimizer")


def test_find_optimizers_filters() -> None:
    assert len(find_optimizers()) == len(ALGORITHMS)
    assert len(find_optimizers(primary_only=True)) == 123

    gwo_family = find_optimizers(family="GWO")
    assert "GreyWolfOptimizer" in gwo_family
    assert "RandomWalkGreyWolfOptimizer" in gwo_family
    assert find_optimizers(family="gwo") == gwo_family

    swarm_adaptive = find_optimizers("Adaptive", taxonomy="swarm")
    assert "AdaptiveBatAlgorithm" in swarm_adaptive
    assert "AdaptiveDifferentialEvolution" not in swarm_adaptive

    glob_hits = find_optimizers("*ParticleSwarm*")
    assert "ParticleSwarmOptimization" in glob_hits
    assert "QuantumBehavedParticleSwarmOptimization" in glob_hits

    paper_derived = find_optimizers(note="paper-derived", taxonomy=("quantum", "swarm"))
    assert "QuantumGeneticAlgorithm" in paper_derived
    assert "GreyWolfOptimizer" not in paper_derived

    with_w = find_optimizers(
        family="PSO", where=lambda m: "w" in m.model_class.__annotations__
    )
    assert "ParticleSwarmOptimization" in with_w

    with pytest.raises(ValueError, match="Unknown taxonomy"):
        find_optimizers(taxonomy="nonexistent")
