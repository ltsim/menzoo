"""Compare optimizers on an opfunu benchmark with an evaluation budget."""

import cmenpy as cm
import numpy as np
import opfunu
from numpy.typing import NDArray

import menzoo as mz

quartic = opfunu.get_functions_by_classname("Quartic")[0](ndim=3)


def objective(x: NDArray[np.float64]) -> float:
    return float(quartic.evaluate(x))


bounds = [(-5.0, 5.0)] * 3
names = [
    "GreyWolfOptimizer",
    "ParticleSwarmOptimization",
    "DifferentialEvolution",
    "RandomSearch",
]

for name in names:
    model = mz.get_optimizer(name)(seed=1)
    fitness, _ = model.solve(
        objective,
        bounds,
        epochs=100,
        pop_size=15,
        terminator=cm.MaxEvaluation(nfe=1_000),
        history=cm.Tracker(),
    )
    print(f"{name:28s} fitness={fitness:.6e}  stop={model.report.reason}")
