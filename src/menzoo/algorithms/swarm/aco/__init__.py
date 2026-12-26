"""Continuous ant colony optimization (ACO) family.

Implements a continuous archive-based pheromone adaptation inspired by
``AS_rank`` (Dorigo & Stützle, 2004), distinct from the discrete Ant System
of Dorigo, Maniezzo & Colorni (1996). A solution archive carries pheromone
weights that evaporate by ``evaporation`` and receive rank-based deposits
from the top half of finite solutions; new ants are Gaussian samples around
archive members chosen proportionally to pheromone and spread by ``q``
times the finite-archive standard deviation, followed by ``(n + n) -> n``
elitist selection.

Operator inventory:

* `sample`
  — Gaussian-kernel
  sample around archive means (``@cm.vectorize``).
*``uniform``/``bounds``/``clip``— inherited seeding,
  bound expansion and bound repair from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

References:
    Dorigo, M., & Stützle, T. (2004). *Ant Colony Optimization*. MIT Press.
    Dorigo, M., Maniezzo, V., & Colorni, A. (1996). Ant System:
    Optimization by a colony of cooperating agents. *IEEE Transactions on
    Systems, Man, and Cybernetics - Part B*, 26(1), 29-41."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.aco.operators import (
    AntColonyOptimizationOperatorMixin,
)

__all__ = [
    "AntColonyOptimization",
    "AntColonyOptimizationOperatorMixin",
]


@cm.template
class AntColonyOptimization(AntColonyOptimizationOperatorMixin):
    """Continuous archive-based ant colony optimization.

    Inspired by ``AS_rank`` (Dorigo & Stützle, 2004) and distinct from the
    discrete Ant System (Dorigo, Maniezzo & Colorni, 1996) and from ACOR.
    The solution archive pheromone decays by ``evaporation`` and is
    reinforced by the top ``max(n // 2, 1)`` finite solutions; new ants are
    Gaussian samples around pheromone-weighted archive members with spread
    ``q`` through `sample`, merged with the archive under ``(n + n) -> n``
    elitist selection.

    Attributes:
        evaporation: pheromone evaporation rate.
        q: spread multiplier for the archive standard deviation.
        pheromone: archive weight per ant; evaporated and rank-reinforced."""

    evaporation: cm.Argument[float, (1e-4, 1.0), 0.1]
    q: cm.Argument[float, (1e-4, 5.0), 1.0]

    pheromone: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the colony uniformly inside the bounds and reset pheromone.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.pheromone = np.ones(pop.size, dtype=float)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one continuous archive-based ant generation.

        Evaporates pheromone, reinforces the top ``max(n // 2, 1)`` finite
        solutions, samples ``n`` archive members proportionally to
        pheromone, draws Gaussian candidates through `sample`, evaluates
        them in a snapshot buffer, and performs ``(n + n) -> n`` elitist
        selection while keeping ``pheromone`` aligned with survivors.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float).copy()
        f = cm.cast(pop.F[:n], float).copy()
        key = -f if ctx.sense == "max" else f
        key = np.where(np.isfinite(key), key, np.inf)
        order = np.argsort(key, kind="stable")

        ph = cm.cast(self.pheromone, float).copy()
        if ph.shape != (n,) or not np.all(np.isfinite(ph)):
            ph = np.ones(n, dtype=float)

        ph *= 1.0 - float(self.evaporation)
        w_top = max(n // 2, 1)
        for k in range(w_top):
            idx = int(order[k])
            if np.isfinite(f[idx]):
                ph[idx] += (w_top - k) / w_top

        finite = np.isfinite(f)
        probs = np.where(finite, np.maximum(ph, 0.0), 0.0)
        total_p = float(np.sum(probs))
        if not np.isfinite(total_p) or total_p <= 0.0:
            probs = finite.astype(float) if np.any(finite) else np.ones(n, dtype=float)
            total_p = float(np.sum(probs))
        probs = probs / total_p

        low, high = self.bounds(bounds)
        if np.sum(finite) >= 2:
            spread = np.std(x[finite], axis=0, keepdims=True)
        else:
            spread = (high - low)[None, :]
        sig = float(self.q) * spread + 1e-12

        pick = rng.choice(n, size=n, p=probs)
        new_x = self.clip(
            self.sample(x[pick], sig, rng.standard_normal((n, ndim))), low, high
        )

        n_pop = cm.PopulationSwarm(ctx.buff.snapshot)
        n_pop.compute << new_x

        arch_rows = cm.cast(pop.access[:n], float).copy()
        child_rows = cm.cast(n_pop.access[:n], float).copy()
        child_f = cm.cast(n_pop.F[:n], float).copy()

        merged = np.vstack([arch_rows, child_rows])
        merged_f = np.concatenate([f, child_f])
        merged_key = -merged_f if ctx.sense == "max" else merged_f
        merged_key = np.where(np.isfinite(merged_key), merged_key, np.inf)
        top = np.argsort(merged_key, kind="stable")[:n]

        pop.assign[np.arange(n)] << merged[top]  # ty: ignore[invalid-argument-type]

        pos_ph = ph[ph > 0.0]
        child_ph = float(np.median(pos_ph)) if pos_ph.size > 0 else 1.0
        new_ph = np.empty(n, dtype=float)
        for out_i, src_i in enumerate(top):
            if src_i < n:
                new_ph[out_i] = ph[src_i]
            else:
                new_ph[out_i] = child_ph
        self.pheromone = new_ph
