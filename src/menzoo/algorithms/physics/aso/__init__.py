"""Atom search optimization (ASO) family.

**Model.** Each atom carries a velocity and an acceleration; the
acceleration comes from a mass-weighted sum of Lennard-Jones forces
exerted by its ``k`` nearest neighbours.

**Metaphor.** Atomic interaction: an atom feels an attraction or
repulsion from each neighbour depending on the ratio of their
separation to its mean separation, normalized by a geometric constraint
``rs`` clamped into ``[rsmin, rsmax]``.

**Balance.** The ``k``-best set grows as $k = n - (n - 2) sqrt(t)$
(exploration early, exploitation late) while the gravitational constant
$G = exp(-20 t)$ and interaction strength $c = (1 - t)^3$ decay.

**Operators.** `drift`
  (the
position update,``@cm.vectorize``) and
`velocity_update`
  (the stored
velocity,``@cm.vectorize``) plus the inherited globals ``self.uniform``,
``self.clip``,``self.greedy`` and ``self.bounds``.

**Reference.** Zhao, W., Wang, L., & Zhang, Z. (2019). Atom search
optimization and its application to optimal reactive power dispatch.
*Knowledge-Based Systems*, 163, 283-297."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.physics.aso.operators import (
    AtomSearchOptimizationOperatorMixin,
)

__all__ = [
    "AtomSearchOptimization",
    "AtomSearchOptimizationOperatorMixin",
]


@cm.template
class AtomSearchOptimization(AtomSearchOptimizationOperatorMixin):
    """Atom search optimization.

    Zhao, W., Wang, L., & Zhang, Z. (2019). Atom search optimization and
    its application to optimal reactive power dispatch. *Knowledge-Based
    Systems*, 163, 283-297. Mass, Lennard-Jones potential, geometric
    constraint and adaptive ``k``-best drive the atomic motion, with a
    greedy replacement and a random restart when the best does not
    improve.

    Attributes:
        alpha: interaction-strength weighting.
        beta: best-atom attraction weighting.
        velocity: Stored velocity of each atom.
        mass: Normalized mass of each atom derived from fitness."""

    alpha: cm.Argument[int, (1, 100), 10]
    beta: cm.Argument[float, (0.0, 1.0), 0.2]

    velocity: cm.Variable[np.ndarray]
    mass: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the atoms, their velocities and the mass vector.

        The population and initial velocities are sampled uniformly
        inside the bounds;``mass`` starts at zero.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        n, ndim = pop.size, ctx.bounds.ndim
        self.uniform(pop, ctx)
        low, high = self.bounds(ctx.bounds)
        self.velocity = np.asarray(ctx.rng.uniform(low, high, (n, ndim)))
        self.mass = np.zeros(n, dtype=float)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one atomic-motion generation.

        In order: recompute masses from the mass-normalized fitness,
        build the adaptive ``k``-best set and accumulate the
        Lennard-Jones acceleration, take the`drift`step and
        store`velocity_update`, greedy-select, then randomly
        restart a victim when the best did not improve.

        Args:
            e: current epoch index (drives ``k``,``G`` and ``c``).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        it = (e + 1) / ctx.epochs
        eps = 2.0 ** (-52)

        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = np.asarray(x[int(order[0])], dtype=float)

        value = self.finite_cost(f, ctx.sense)
        spread = np.max(value) - np.min(value) + 1e-12
        raw = np.exp(-(value - np.max(value)) / spread)
        mass = raw / (np.sum(raw) + 1e-12)
        self.mass = np.asarray(mass, dtype=float)

        k_best = int(n - (n - 2) * np.sqrt(it)) + 1
        k_best = int(min(max(k_best, 2), n))
        k_idx = np.asarray(order[:k_best])
        mk_avg = np.mean(x[k_idx], axis=0)
        big_g = float(np.exp(-self.GRAVITY_DECAY * it))
        c = (1.0 - it) ** self.COMPRESSIBILITY_EXPONENT
        rsmin = self.RS_MIN_BASE + self.RS_MIN_SWING * np.sin(it * np.pi / 2.0)
        rsmax = self.RS_MAX

        acc = np.zeros((n, ndim), dtype=float)
        for i in range(n):
            dist_avg = float(np.linalg.norm(x[i] - mk_avg))
            temp = np.zeros(ndim, dtype=float)
            for k in k_idx:
                radius = float(np.linalg.norm(x[i] - x[int(k)]))
                rs = radius / (dist_avg + eps)
                rs = float(min(max(rs, rsmin), rsmax))
                inv = -1.0 / (rs + eps)
                potential = c * (
                    self.LJ_REPULSION * inv ** (self.LJ_REPULSION + 1)
                    - self.LJ_ATTRACTION * inv ** (self.LJ_ATTRACTION + 1)
                )
                temp += (
                    potential * rng.random(ndim) * (x[int(k)] - x[i]) / (radius + eps)
                )
            acc[i] = (
                big_g
                * (float(self.alpha) * temp + float(self.beta) * (gbest - x[i]))
                / (mass[i] + eps)
            )

        vel = cm.cast(self.velocity, float)
        if vel.shape != (n, ndim):
            vel = np.zeros((n, ndim), dtype=float)
        rand_u = np.asarray(rng.random((n, ndim)), dtype=float)
        new_x = self.drift(x, vel, acc, rand_u)
        self.velocity = self.velocity_update(vel, acc, rand_u)

        low, high = self.bounds(bounds)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

        f_new = cm.cast(pop.F[:n], float)
        cur = int(cm.best_index(f_new, ctx.sense))
        g_val = float(f_new[int(order[0])]) if int(order[0]) < n else float("inf")
        if self.improves(float(f_new[cur]), g_val, ctx.sense):
            pass
        else:
            victim = int(rng.integers(0, n))
            solo = cm.cast(pop.X[:n], float)
            solo[victim] = cm.cast(pop.X[:n], float)[cur]
            self.greedy(ctx.buff, pop, self.clip(solo, low, high), ctx.sense)
