"""Solve a permutation problem using cmenpy discrete spaces."""

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

import menzoo as mz


def weighted_index(perm: NDArray[np.float64]) -> float:
    return float(np.sum(perm * np.arange(len(perm))))


model = mz.get_optimizer("GreyWolfOptimizer")(seed=1)
best_cost, best_order = model.solve(
    weighted_index,
    space=cm.permutations(8),
    epochs=50,
    pop_size=20,
)

print(f"Best cost:  {best_cost}")
print(f"Best order: {best_order.tolist()}")
