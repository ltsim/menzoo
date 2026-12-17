"""0/1 Knapsack problem using cmenpy.knapsack."""

import cmenpy as cm
import numpy as np

import menzoo as mz

weights = np.array([2.0, 3.0, 4.0, 5.0, 9.0, 7.0])
values = np.array([3.0, 4.0, 5.0, 8.0, 10.0, 7.0])
capacity = 15.0

best_val, best_items = mz.get_optimizer("GreyWolfOptimizer")(seed=1).solve(
    lambda picked: float(np.dot(picked, values)),
    space=cm.knapsack(weights, values, capacity),
    sense="max",
    epochs=50,
    pop_size=20,
)

print(f"Best value:   {best_val:.1f}")
print(f"Total weight: {np.dot(best_items, weights):.1f}")
print(f"Items picked: {best_items.tolist()}")
