"""Mixed discrete/categorical/binary optimization using cmenpy.Space."""

import cmenpy as cm
import numpy as np

import menzoo as mz

space = cm.Space(
    integer=(1, 10, 2),
    string=("fast", "accurate"),
    binary=3,
)

best_cost, best_sol = mz.get_optimizer("DifferentialEvolution")(seed=1).solve(
    lambda sol: float(
        np.sum((sol[0] - 4) ** 2)
        + np.sum(sol[2])
        + (0.0 if sol[1][0] == "accurate" else 2.5)
    ),
    space=space,
    epochs=60,
    pop_size=20,
)

ints, modes, bits = best_sol
print(f"Best cost: {best_cost:.2f}")
print(f"Integers:  {ints.tolist()}, mode: {modes[0]}, bits: {bits.tolist()}")
