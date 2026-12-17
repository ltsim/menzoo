"""Select the best k items out of n using cmenpy.choose."""

import cmenpy as cm
import numpy as np

import menzoo as mz

scores = np.array([4.0, 9.0, 2.0, 7.0, 5.0, 8.0, 1.0, 6.0])

best_score, best_mask = mz.get_optimizer("ParticleSwarmOptimization")(seed=1).solve(
    lambda mask: float(np.dot(mask, scores)),
    space=cm.choose(len(scores), 3),
    sense="max",
    epochs=50,
    pop_size=20,
)

print(f"Best score: {best_score:.1f}")
print(f"Best mask:  {best_mask.tolist()}")
