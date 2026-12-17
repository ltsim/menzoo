"""Compare several optimizers on a TSPLIB instance using cm.permutations.

Usage::

    uv run --with tsp-core --with matplotlib \\
        python examples/travels/tsp_compare.py
"""

import cmenpy as cm
import matplotlib.pyplot as plt
import numpy as np
import tsplib

import menzoo as mz

TSPLIB_INSTANCE = """\
NAME: grid16
TYPE: TSP
DIMENSION: 16
EDGE_WEIGHT_TYPE: EUC_2D
NODE_COORD_SECTION
1 10 10
2 10 30
3 10 50
4 10 70
5 30 70
6 50 70
7 70 70
8 70 50
9 70 30
10 70 10
11 50 10
12 30 10
13 25 25
14 25 55
15 55 55
16 55 25
EOF
"""

problem = tsplib.parse(TSPLIB_INSTANCE)
nodes = list(problem.get_nodes())
dist = np.array(
    [[float(problem.get_weight(u, v)) for v in nodes] for u in nodes],
    dtype=float,
)

names = [
    "GreyWolfOptimizer",
    "DifferentialEvolution",
    "ParticleSwarmOptimization",
    "TabuSearch",
]

fig, ax = plt.subplots(figsize=(7, 4.5))
for name in names:
    model = mz.get_optimizer(name)(seed=1)
    best_len, _ = model.solve(
        lambda tour: float(dist[tour, np.roll(tour, -1)].sum()),
        space=cm.permutations(len(nodes)),
        epochs=80,
        pop_size=20,
        terminator=cm.MaxEvaluation(nfe=1_000),
        history=cm.Tracker(),
    )
    trace = model.history.trace
    xs = [r[0] for r in trace] + [model.report.nfe]
    ys = [r[1] for r in trace] + [best_len]
    ax.step(xs, ys, where="post", label=f"{name} ({best_len:.0f})")
    print(f"{name:28s} length={best_len:.2f}")

ax.set_title(f"{problem.name} — cm.permutations comparison")
ax.set_xlabel("Evaluations")
ax.set_ylabel("Tour length")
ax.legend()
ax.grid(True, alpha=0.25)
fig.tight_layout()
plt.show()
