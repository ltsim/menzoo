"""Compare cm.permutations vs cm.tours (2-opt/Or-opt) on a random 20-city TSP."""

import cmenpy as cm
import numpy as np

import menzoo as mz

rng = np.random.default_rng(0)
cities = rng.random((20, 2))
dist = np.linalg.norm(cities[:, None] - cities[None], axis=2)

perm_len, _ = mz.get_optimizer("GreyWolfOptimizer")(seed=1).solve(
    lambda tour: float(dist[tour, np.roll(tour, -1)].sum()),
    space=cm.permutations(len(cities)),
    epochs=80,
    pop_size=25,
)

tour_len, _ = mz.get_optimizer("GreyWolfOptimizer")(seed=1).solve(
    lambda tour: float(dist[tour, np.roll(tour, -1)].sum()),
    space=cm.tours(dist),
    epochs=80,
    pop_size=25,
)

print(f"cm.permutations length: {perm_len:.4f}")
print(f"cm.tours length:        {tour_len:.4f}")
