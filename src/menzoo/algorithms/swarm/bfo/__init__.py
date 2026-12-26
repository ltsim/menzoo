"""Bacterial foraging optimization (BFO) family.

Models the chemotaxis of *E. coli*: a bacterium tumbles in a random
direction, then swims along it while nutrients keep improving, accumulating a
"health" score; poor foragers are eliminated and successful ones reproduce
(or split). The metaphor is bacterial chemotaxis and evolution; the balance
is the tumble/swim alternation (exploitation along a good direction) against
the elimination-dispersal jumps (exploration).

Operator inventory (all vectorized):

* `bfo_tumble`
  -- the
  tumble/swim step along a normalised direction (``@cm.precompile``,
  parallel: it needs a within-row norm but rows stay independent).
* `abfo_swim`
  -- the guided
  chemotaxis step of the adaptive variant (``@cm.vectorize``).
*``greedy``/``clip``/``score``/``beats``/``uniform``/``bounds``--
  inherited elitist selection, bound repair, snapshot scoring, comparison,
  seeding and bound expansion from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

References:
Passino, K. M. (2002). Biomimicry of bacterial foraging for distributed
optimization and control. *IEEE Control Systems Magazine*, 22(3), 52-67.
Nguyen, T., Nguyen, B. M., & Nguyen, G. (2019). Building resource
auto-scaler with functional-link neural network and adaptive bacterial
foraging optimization. In *TAMC 2019* (pp. 501-517). Springer."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.bfo.abfo import (
    AdaptiveBacterialForagingOptimization,
)
from menzoo.algorithms.swarm.bfo.operators import (
    BacterialForagingOptimizationOperatorMixin,
)

__all__ = [
    "AdaptiveBacterialForagingOptimization",
    "BacterialForagingOptimization",
    "BacterialForagingOptimizationOperatorMixin",
]


@cm.template
class BacterialForagingOptimization(BacterialForagingOptimizationOperatorMixin):
    """Bacterial foraging optimization (BFO).

    Passino, K. M. (2002). Biomimicry of bacterial foraging for distributed
    optimization and control. *IEEE Control Systems Magazine*, 22(3), 52-67.
    Chemotaxis (tumble plus swim) with a health-based
    reproduction/elimination dispersal.

    Attributes:
        step_size: chemotactic run length ``C``.
        n_swim: number of swim steps per chemotactic tumble.
        n_chemotaxis: reproduction cadence in epochs.
        n_repro: elimination-dispersal cadence in reproduction cycles.
        p_ed: elimination-dispersal probability.
        health: running normalized cost total accumulated across epochs."""

    step_size: cm.Argument[float, (1e-4, 2.0), 0.1]
    n_swim: cm.Argument[int, (1, 20), 4]
    n_chemotaxis: cm.Argument[int, (1, 50), 4]
    n_repro: cm.Argument[int, (1, 20), 4]
    p_ed: cm.Argument[float, (0.0, 1.0), 0.25]

    health: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the bacteria and reset the health counters.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.health = np.zeros(pop.size, dtype=float)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one BFO epoch: tumble, swim, health, reproduction, dispersal.

        Pipeline: unconditionally tumble every bacterium along a random
        direction, take up to ``n_swim`` active-only swims along that
        direction while fitness keeps improving, accumulate normalized
        minimization cost into ``health``, reproduce every ``n_chemotaxis``
        epochs, and apply elimination-dispersal every
        ``n_chemotaxis * n_repro`` epochs.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        low, high = self.bounds(bounds)
        worst = np.inf if ctx.sense == "min" else -np.inf

        x = cm.cast(pop.X[:n], float).copy()
        direction = rng.uniform(-1.0, 1.0, (n, ndim))
        step = np.full(n, float(self.step_size))

        # Unconditional tumble (Passino 2002 Eq. 3)
        prev_f = cm.cast(pop.F[:n], float).copy()
        cand = self.clip(self.bfo_tumble(x, direction, step), low, high)
        t_pop = cm.PopulationSwarm(ctx.buff.snapshot)
        t_pop.compute[np.arange(n)] << cand
        pop.assign[np.arange(n)] << t_pop.access[:n]  # ty: ignore[invalid-argument-type]
        cur_x = cm.cast(pop.X[:n], float).copy()
        cur_f = cm.cast(pop.F[:n], float).copy()

        # Active-only swim (Passino 2002 steps 3.b-3.f.ii):
        # only bacteria whose tumble improved over prev_f swim.
        cur_f_safe = np.where(np.isfinite(cur_f), cur_f, worst)
        prev_f_safe = np.where(np.isfinite(prev_f), prev_f, worst)
        improved_tumble = cm.cast(cm.is_best((cur_f_safe, prev_f_safe), ctx.sense), int)
        active = np.zeros(n, dtype=bool)
        active[improved_tumble] = True
        for _ in range(max(int(self.n_swim), 0)):
            if not np.any(active):
                break
            idx = np.flatnonzero(active)
            m = idx.size
            swim = self.clip(
                self.bfo_tumble(cur_x[idx], direction[idx], step[idx]), low, high
            )
            s_pop = cm.PopulationSwarm(ctx.buff.snapshot)
            s_pop.compute[np.arange(m)] << swim
            sf_raw = cm.cast(s_pop.F[:m], float)
            sf = np.where(np.isfinite(sf_raw), sf_raw, worst)
            cf = np.where(np.isfinite(cur_f[idx]), cur_f[idx], worst)
            won_idx = cm.cast(cm.is_best((sf, cf), ctx.sense), int)
            won = np.zeros(m, dtype=bool)
            won[won_idx] = True
            if np.any(won):
                src_idx = np.flatnonzero(won)
                dst_idx = idx[won]
                pop.assign[dst_idx] << s_pop.access[src_idx]  # ty: ignore[invalid-argument-type]
                cur_x[dst_idx] = cm.cast(s_pop.X[:m], float)[src_idx].copy()
                cur_f[dst_idx] = sf_raw[won].copy()
            active[idx[~won]] = False

        # Normalized health accumulation (lower cost = healthier)
        health = cm.cast(self.health, float).copy()
        if health.shape != (n,):
            health = np.zeros(n, dtype=float)
        c = self.cost(cm.cast(pop.F[:n], float), ctx.sense)
        finite_c = c[np.isfinite(c)]
        c_fill = float(np.max(finite_c)) if finite_c.size > 0 else 0.0
        c = np.where(np.isfinite(c), c, c_fill)
        health = health + c

        # Reproduction every n_chemotaxis epochs
        n_c = max(int(self.n_chemotaxis), 1)
        n_r = max(int(self.n_repro), 1)
        if (e + 1) % n_c == 0:
            finite_h = health[np.isfinite(health)]
            h_fill = float(np.max(finite_h)) if finite_h.size > 0 else 0.0
            h_safe = np.where(np.isfinite(health), health, h_fill)
            order = np.argsort(h_safe, kind="stable")
            half = n // 2
            if half > 0:
                best = order[:half]
                worst_rows = order[n - half :]
                pop.assign[worst_rows] << pop.access[best]  # ty: ignore[invalid-argument-type]
            health = np.zeros(n, dtype=float)

        # Elimination-Dispersal every n_chemotaxis * n_repro epochs
        if (e + 1) % (n_c * n_r) == 0:
            disp = rng.random(n) < float(self.p_ed)
            if np.any(disp):
                disp_idx = np.flatnonzero(disp)
                m = int(disp_idx.size)
                fresh = rng.uniform(low, high, (m, ndim))
                d_pop = cm.PopulationSwarm(ctx.buff.snapshot)
                d_pop.compute[np.arange(m)] << fresh
                pop.assign[disp_idx] << d_pop.access[:m]  # ty: ignore[invalid-argument-type]
                health[disp_idx] = 0.0

        self.health = health
