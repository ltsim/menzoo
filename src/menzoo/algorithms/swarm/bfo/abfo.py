"""AdaptiveBacterialForagingOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.bfo.operators import (
    BacterialForagingOptimizationOperatorMixin,
)

__all__ = ["AdaptiveBacterialForagingOptimization"]


@cm.template
class AdaptiveBacterialForagingOptimization(BacterialForagingOptimizationOperatorMixin):
    """Adaptive bacterial foraging optimization (ABFO).

    Nguyen, T., Nguyen, B. M., & Nguyen, G. (2019). Building resource
    auto-scaler with functional-link neural network and adaptive bacterial
    foraging optimization. In *TAMC 2019* (pp. 501-517). Springer.
    Chemotaxis along the guided direction $(gbest - x) + (pbest - x)$ with
    fitness-proportional steps between ``C_s`` and ``C_e`` (scaled by the
    search-space span), nutrient counting, colony splitting and
    elimination-dispersal.

    Attributes:
        C_s: step length at zero fitness fraction.
        C_e: step length at unit fitness fraction.
        Ped: elimination-dispersal probability.
        Ns: number of guided chemotaxis steps per epoch.
        N_adapt: nutrient starvation threshold magnitude.
        N_split: nutrient threshold above which a bacterium splits.
        pbest: best position seen per bacterium.
        pbest_f: best fitness seen per bacterium.
        gbest: global best position seen so far.
        gbest_f: global best fitness seen so far.
        nutrients: nutrient counter per bacterium driving split and dispersal."""

    C_s: cm.Argument[float, (0.0, 2.0), 0.1]
    C_e: cm.Argument[float, (0.0, 1.0), 0.001]
    Ped: cm.Argument[float, (0.0, 1.0), 0.01]
    Ns: cm.Argument[int, (2, 100), 4]
    N_adapt: cm.Argument[int, (0, 4), 2]
    N_split: cm.Argument[int, (5, 50), 40]

    pbest: cm.Variable[np.ndarray]
    pbest_f: cm.Variable[np.ndarray]
    gbest: cm.Variable[np.ndarray]
    gbest_f: cm.Variable[float]
    nutrients: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the colony and initialise pbest, gbest and nutrient counters.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        x = cm.cast(pop.X[: pop.size], float).copy()
        f = cm.cast(pop.F[: pop.size], float).copy()
        self.pbest = x.copy()
        self.pbest_f = f.copy()
        self.nutrients = np.zeros(pop.size, dtype=float)
        worst = np.inf if ctx.sense == "min" else -np.inf
        f_safe = np.where(np.isfinite(f), f, worst)
        best_i = int(cm.best_index(f_safe, ctx.sense))
        self.gbest = x[best_i].copy()
        self.gbest_f = float(f[best_i])

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one ABFO epoch: guided chemotaxis, split, disperse.

        Pipeline: build the guided direction toward ``gbest``/``pbest`` and
        sign-invariant fitness-proportional steps, take up to ``Ns`` masked
        chemotaxis steps updating pbest and nutrients, then split
        high-nutrient bacteria toward ``gbest`` and disperse starved or jumpy
        ones to random spots while preserving ``gbest`` elitism.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        low, high = self.bounds(bounds)
        span = high - low
        worst = np.inf if ctx.sense == "min" else -np.inf

        x = cm.cast(pop.X[:n], float).copy()
        f = cm.cast(pop.F[:n], float).copy()
        pbest = cm.cast(self.pbest, float).copy()
        pbest_f = cm.cast(self.pbest_f, float).copy()
        nutrients = cm.cast(self.nutrients, float).copy()
        if pbest.shape != (n, ndim) or pbest_f.shape != (n,) or nutrients.shape != (n,):
            pbest = x.copy()
            pbest_f = f.copy()
            nutrients = np.zeros(n, dtype=float)

        gbest = cm.cast(self.gbest, float).copy()
        gbest_f = float(self.gbest_f)
        f_safe = np.where(np.isfinite(f), f, worst)
        best_i = int(cm.best_index(f_safe, ctx.sense))
        cand_gf = float(f_safe[best_i])
        if (
            gbest.shape != (ndim,)
            or not np.isfinite(gbest_f)
            or (np.isfinite(cand_gf) and self.beats(cand_gf, gbest_f, ctx.sense))
        ):
            gbest = x[best_i].copy()
            gbest_f = float(f[best_i])

        # Sign-invariant and max-safe adaptive steps
        c = self.cost(f, ctx.sense)
        finite_c = c[np.isfinite(c)]
        c_fill = float(np.max(finite_c)) if finite_c.size > 0 else 0.0
        c = np.where(np.isfinite(c), c, c_fill)
        c_min, c_max = float(np.min(c)), float(np.max(c))
        quality = (c_max - c) / (c_max - c_min + 1e-12)
        c_s = float(self.C_s)
        c_e = float(self.C_e)
        steps = (c_s - (c_s - c_e) * quality)[:, None] * span[None, :]
        steps = np.maximum(np.asarray(steps, dtype=float), 1e-12)

        # Masked guided chemotaxis loop
        active = np.ones(n, dtype=bool)
        for _ in range(max(int(self.Ns), 1)):
            if not np.any(active):
                break
            idx = np.flatnonzero(active)
            m = idx.size
            delta = (gbest - x[idx]) + (pbest[idx] - x[idx])
            norms = np.linalg.norm(delta, axis=1, keepdims=True)
            rand_u = rng.uniform(-1.0, 1.0, (m, ndim))
            rand_u /= np.linalg.norm(rand_u, axis=1, keepdims=True) + 1e-12
            direction = np.where(norms > 1e-9, delta / (norms + 1e-12), rand_u)
            cand = self.clip(self.abfo_swim(x[idx], direction, steps[idx]), low, high)
            n_pop = cm.PopulationSwarm(ctx.buff.snapshot)
            n_pop.compute[np.arange(m)] << cand
            nf_raw = cm.cast(n_pop.F[:m], float)
            nf_safe = np.where(np.isfinite(nf_raw), nf_raw, worst)
            f_safe_idx = np.where(np.isfinite(f[idx]), f[idx], worst)
            won_idx = cm.cast(cm.is_best((nf_safe, f_safe_idx), ctx.sense), int)
            won = np.zeros(m, dtype=bool)
            won[won_idx] = True
            if np.any(won):
                src = np.flatnonzero(won)
                dst = idx[won]
                pop.assign[dst] << n_pop.access[src]  # ty: ignore[invalid-argument-type]
                x[dst] = cm.cast(n_pop.X[:m], float)[src].copy()
                f[dst] = nf_raw[won].copy()
                pf_safe = np.where(np.isfinite(pbest_f[dst]), pbest_f[dst], worst)
                f_dst_safe = np.where(np.isfinite(f[dst]), f[dst], worst)
                bp_idx = cm.cast(cm.is_best((f_dst_safe, pf_safe), ctx.sense), int)
                if bp_idx.size > 0:
                    bp_dst = dst[bp_idx]
                    pbest[bp_dst] = x[bp_dst].copy()
                    pbest_f[bp_dst] = f[bp_dst].copy()
            nutrients[idx[won]] += 1.0
            nutrients[idx[~won]] -= 1.0
            active[idx[~won]] = False

        # Vectorized split and disperse (mutually exclusive)
        split_at = max(int(self.N_split), 1)
        n_adapt = int(self.N_adapt)
        ped = float(self.Ped)
        split_mask = nutrients > split_at
        disp_mask = (~split_mask) & ((nutrients < -n_adapt) | (rng.random(n) < ped))

        split_idx = np.flatnonzero(split_mask)
        if split_idx.size > 0:
            tt = rng.uniform(0.0, 1.0, (split_idx.size, ndim))
            children = self.clip(tt * x[split_idx] + (1.0 - tt) * gbest, low, high)
            s_pop = cm.PopulationSwarm(ctx.buff.snapshot)
            s_pop.compute[np.arange(split_idx.size)] << children
            cf_raw = cm.cast(s_pop.F[: split_idx.size], float)
            cf_safe = np.where(np.isfinite(cf_raw), cf_raw, worst)
            f_split_safe = np.where(np.isfinite(f[split_idx]), f[split_idx], worst)
            won_idx = cm.cast(cm.is_best((cf_safe, f_split_safe), ctx.sense), int)
            if won_idx.size > 0:
                dst = split_idx[won_idx]
                pop.assign[dst] << s_pop.access[won_idx]
                x[dst] = cm.cast(s_pop.X[won_idx], float).copy()
                f[dst] = cf_raw[won_idx].copy()
                pf_safe = np.where(np.isfinite(pbest_f[dst]), pbest_f[dst], worst)
                f_dst_safe = np.where(np.isfinite(f[dst]), f[dst], worst)
                bp_idx = cm.cast(cm.is_best((f_dst_safe, pf_safe), ctx.sense), int)
                if bp_idx.size > 0:
                    bp_dst = dst[bp_idx]
                    pbest[bp_dst] = x[bp_dst].copy()
                    pbest_f[bp_dst] = f[bp_dst].copy()
            nutrients[split_idx] = 0.0

        disp_idx = np.flatnonzero(disp_mask)
        if disp_idx.size > 0:
            m = int(disp_idx.size)
            fresh = rng.uniform(low, high, (m, ndim))
            d_pop = cm.PopulationSwarm(ctx.buff.snapshot)
            d_pop.compute[np.arange(m)] << fresh
            pop.assign[disp_idx] << d_pop.access[:m]  # ty: ignore[invalid-argument-type]
            x[disp_idx] = cm.cast(d_pop.X[:m], float).copy()
            f[disp_idx] = cm.cast(d_pop.F[:m], float).copy()
            pbest[disp_idx] = x[disp_idx].copy()
            pbest_f[disp_idx] = f[disp_idx].copy()
            nutrients[disp_idx] = 0.0

        # Refresh gbest and preserve elitism
        f_safe = np.where(np.isfinite(f), f, worst)
        best_i = int(cm.best_index(f_safe, ctx.sense))
        cand_gf = float(f_safe[best_i])
        if np.isfinite(cand_gf) and (
            not np.isfinite(gbest_f) or self.beats(cand_gf, gbest_f, ctx.sense)
        ):
            gbest = x[best_i].copy()
            gbest_f = float(f[best_i])
        elif np.isfinite(gbest_f) and (
            not np.isfinite(cand_gf) or self.beats(gbest_f, cand_gf, ctx.sense)
        ):
            worst_i = int(
                np.argmax(f_safe) if ctx.sense == "min" else np.argmin(f_safe)
            )
            e_pop = cm.PopulationSwarm(ctx.buff.snapshot)
            e_pop.compute[np.array([0])] << gbest[None, :]
            ef = float(e_pop.F[0])
            if np.isfinite(ef):
                pop.assign[np.array([worst_i])] << e_pop.access[np.array([0])]  # ty: ignore[invalid-argument-type]
                x[worst_i] = gbest.copy()
                f[worst_i] = ef
                gbest_f = ef
                nutrients[worst_i] = 0.0
                pf_w = float(pbest_f[worst_i])
                if not np.isfinite(pf_w) or self.beats(ef, pf_w, ctx.sense):
                    pbest[worst_i] = gbest.copy()
                    pbest_f[worst_i] = ef

        self.gbest = gbest
        self.gbest_f = gbest_f
        self.pbest = pbest
        self.pbest_f = pbest_f
        self.nutrients = nutrients
