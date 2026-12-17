"""Solve a TSPLIB Traveling Salesman Problem and plot the tour and convergence.

Usage::

    uv run --with tsp-core --with matplotlib \\
        python examples/travels/tsp_tsplib.py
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

model = mz.get_optimizer("GreyWolfOptimizer")(seed=1)
best_length, best_tour = model.solve(
    lambda tour: float(dist[tour, np.roll(tour, -1)].sum()),
    space=cm.tours(dist),
    epochs=60,
    pop_size=20,
    history=cm.Tracker(),
)

print(f"Instance:    {problem.name} ({len(nodes)} cities)")
print(f"Best length: {best_length:.2f}")
print(f"Tour nodes:  {[nodes[int(i)] for i in best_tour]}")

coords = np.array([problem.node_coords[n] for n in nodes], dtype=float)
pts = coords[np.append(best_tour, best_tour[0])]
trace = model.history.trace

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
ax1.plot(pts[:, 0], pts[:, 1], "-o", lw=1.8, ms=6)
ax1.scatter(coords[best_tour[0], 0], coords[best_tour[0], 1], s=110, c="red", zorder=5)
for node_id, (x, y) in zip(nodes, coords, strict=True):
    ax1.annotate(str(node_id), (x, y), xytext=(4, 4), textcoords="offset points")
ax1.set_title(f"{problem.name} tour (length = {best_length:.2f})")
ax1.set_aspect("equal", adjustable="datalim")
ax1.grid(True, alpha=0.25)

xs = [r[0] for r in trace] + [model.report.nfe]
ys = [r[1] for r in trace] + [best_length]
ax2.step(xs, ys, where="post", lw=1.8)
ax2.scatter([r[0] for r in trace], [r[1] for r in trace], s=25, zorder=5)
ax2.set_title("Convergence")
ax2.set_xlabel("Evaluations")
ax2.set_ylabel("Tour length")
ax2.grid(True, alpha=0.25)

fig.tight_layout()
plt.show()
