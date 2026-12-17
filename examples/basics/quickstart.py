"""Minimal quickstart: minimize a sphere function with GreyWolfOptimizer."""

import numpy as np
from numpy.typing import NDArray

import menzoo as mz


def sphere(x: NDArray[np.float64]) -> float:
    return float(np.sum(x * x))


optimizer = mz.get_optimizer("GreyWolfOptimizer")(seed=1)
best_fitness, best_point = optimizer.solve(
    sphere,
    bounds=[(-5.0, 5.0)] * 3,
    epochs=50,
    pop_size=20,
)

print(f"Best fitness: {best_fitness:.6e}")
print(f"Best point:   {best_point}")
