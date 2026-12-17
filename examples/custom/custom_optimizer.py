"""Declare a custom optimizer with @cm.declare() and inspect compiled kernels."""

import cmenpy as cm
import numpy as np
from numpy.typing import NDArray

import menzoo as mz


@cm.declare()
def jitter_search(_args, epoch, ctx):
    buff, bounds, rng = ctx.buff, ctx.bounds, ctx.rng
    pop = cm.PopulationSwarm(buff)
    pop.compute << bounds.sample(rng, pop.size)

    for _ in epoch:
        candidates = cm.cast(pop.X[: pop.size], float) + rng.uniform(
            -0.5, 0.5, (pop.size, bounds.ndim)
        )
        pop.compute << bounds.clip(candidates)


def sphere(x: NDArray[np.float64]) -> float:
    return float(np.sum(x * x))


best_fitness, best_point = jitter_search.solve(
    sphere,
    bounds=[(-5.0, 5.0)] * 3,
    epochs=40,
    pop_size=15,
)
print(f"Custom best fitness: {best_fitness:.6e}")

gwo = mz.get_optimizer("GreyWolfOptimizer")(seed=1)
print("GWO compiled operators:", sorted(mz.prepare(gwo)))
